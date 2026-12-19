# Ling Max

Ling Max extends `BailingMoeV3ForCausalLM` and its
`BailingMoeV3VLForConditionalGeneration` wrapper with non-split attention
residuals, latent routed experts, PowLU, and Ling compressed sparse attention
(CSA). Use a checkpoint that includes the trained indexer and residual weights.

## Checkpoint contract

Keep the checkpoint's real configuration. In particular:

- `use_attention_residual=true` enables `attn_res_proj`, `mlp_res_proj`, and
  `final_res_proj`. The non-split write interval is
  `attention_residual_block_size // 2`; split mode is rejected.
- `use_latent_moe=true` projects the routed expert input to
  `int(hidden_size / latent_moe_scale_factor)`. Routing is in that latent space;
  shared experts remain at the original hidden width. The standard MoE runner
  receives both inputs, reduces the routed result before the up projection,
  and combines it with the shared output. MegaMoE retains its separate
  sequence-parallel implementation.
- `use_power_adaptive_activation=true` takes precedence over `hidden_act` and
  uses PowLU with `power_adaptive_m` in dense, shared, and routed experts.
- Max configurations use MLA every `layer_group_size` layers and at the final
  layer. The trailing short group retains KDA until that final layer. Existing
  non-Max checkpoints retain their previous scheduling convention.
  A list-valued schedule is authoritative: `1` is KDA and `0` is MLA/CSA.
- `index_topk` plus `index_compress_ratio > 1` enables CSA. Do not add these
  fields to a checkpoint that has no trained indexer weights.
  Sparse MLA uses the same pool size on Hopper and Blackwell. vLLM derives
  `index_kpool` from `index_compress_ratio` and rejects conflicting values.
  With a 2048-token budget and compression ratio 4, a query can use up to
  2051 tokens including the unfinished group. The extra columns in the
  2176-wide index buffer are padding. Keep `index_topk` at 2048.
- The text configuration field `index_quant_group_size` controls FP8
  quantization of indexer Q/K activations on Hopper and Blackwell.
  Legacy checkpoints default to 128 (one FP32 scale per head). Set it to 32
  only for CSA checkpoints trained with four independent UE8M0 scales per
  128 channels. The alias `ling_csa_index_quant_group_size` must agree if
  both fields are present. Expert weight groups do not select this layout.
  Both encodings occupy 132 bytes per compressed key. Start with a fresh
  cache when changing groups and use the same layout on all workers.
- MXFP8 `weight_scale_inv` names are mapped to the ModelOpt MXFP8 scale names.
  Scale encodings, parameter exclusions, and all shard shapes must be checked
  against the delivered checkpoint. Required new parameters cannot be silently
  omitted during loading.
- MLA exports may store BF16 `w_kc[heads, nope, latent]` and
  `w_vc[heads, latent, value]` instead of `kv_b_proj.weight`. The loader joins
  `w_kc` with transposed `w_vc` per head before TP sharding. Pairs can span
  interleaved VL checkpoint shards. Each projection must use exactly one
  format per load. Duplicate projections, incomplete pairs, and mixed formats
  raise an error. Independent reloads may use a different format.
- `routed_experts_quant_method=mxfp4` dispatches routed experts separately to
  the MXFP4 method, with E2M1 packed weights and E8M0 scales per 32 values.
  Ordinary quantized linears retain MXFP8. `modules_to_not_convert` is honored
  across VL prefix remapping, whole modules and component-boundary suffixes;
  `mlp.gate` does not exclude `mlp.gate_up_proj`. KDA keeps excluded `b_proj`
  separate from the quantized QKV projection.

## Runtime requirements

CSA requires CUDA, BF16 activations, disabled prefix caching and `DCP=PCP=1`.
Prefill uses the scheduler's CPU query offsets and sequence lengths once
per metadata object. Ring IDs and slot mappings stay on the GPU. When a
custom metadata producer omits the CPU lengths, eager prefill copies them
once per metadata object. Scoring uses bounded tiles. Single-token decode
reads lengths and page tables on the GPU and replays the full model graph.
Set compilation mode to 0 to exercise CUDA Graph
independently of Inductor. Fixed-shape decode scratch scales with the capture
batch size and the configured maximum context length. Text RoPE and three-axis
VideoRoPE are supported. Speculative commit and cross-layer index reuse are
unsupported.

CSA reuses QSA's raw-state circular cache and compressed-page ownership, and
feeds expanded token indices into sparse MLA. It retains Ling's learned
pooling gate/APE, learned DSA head gate, Hadamard transform, and FP8 index keys.
Ordinary MLA KV remains at token granularity. Null warmup/padding rings are
inert, and index writes address the real page/row strides instead of flattening
a possibly non-contiguous virtual-cache view.

VL CSA retains each raw block's exact signed int64 T/H/W coordinates across
prefill chunks and decode. Completed keys rotate at their first token's
coordinate, not at the logical block number. The explicit rotary width is 64;
`partial_rotary_factor` does not halve it again. The default unscaled CSA
VideoRoPE path keeps FP32 sin/cos and products, supports signed coordinates in
the reference's enlarged range, and casts the result back to the input dtype.

PowLU is wired through the modular activation interface, including standard
DeepGEMM and Triton expert paths. Backends with fixed activation kernels must
reject it. Half/BF16 PowLU inputs use FP32 internal math and round after the
gated multiply, matching the SGLang kernel contract. Humming supports PowLU through
its fused activation expression and rejects activation clipping.
Standard Marlin's activation callback supports PowLU for MXFP4.
For multi-token PowLU batches without an expert map, Marlin keeps routes
within each expert in a stable order. Changing that order can change BF16
rounding and greedy outputs. Kernel selection
and full-model accuracy still require validation on the target deployment.

Reduced real-weight runs on H20-3e exercised 8 layers at TP2 and 16 layers at
TP4, including text, image input and a 2053-token prompt with chunked prefill.
These are execution smoke checks, not model-quality or performance results.
After adding the split MLA KV projection loader, the full 94-layer VL checkpoint
scored 1211/1319 (91.81%) on GSM8K on two 8-GPU H20-3e nodes with PP2/TP8 and
a 49/45 layer split. This used upstream vLLM's five-shot raw-completion prompts
and last-integer scorer, greedy sampling, a 1024-token output cap, 4096-token
maximum context, 512-token prefill chunks and up to 32 active sequences.
There were 49 length-capped outputs and no invalid numerical outputs. This is
not an explicit native-chat thinking/nonthinking comparison or long-context
qualification. Full parameter tracking was enabled during checkpoint loading.
The successful Marlin runs use W8A16 for MXFP8 linears and W4A16 for MXFP4
experts; they do not establish native W8A8 activation-quantization parity.

The VL loader validates required parameters only after all of its streamed
language-model chunks have been consumed. Missing or unrecognized trained
parameters are still errors.

## FlashInfer sparse MLA on H20 and B300

For BF16 activations and BF16 MLA KV, leave the KV cache dtype at `auto`.
The CSA index keys remain FP8. To test a specific sparse backend, pass one
of these overrides to `vllm serve` or the smoke script below. They apply to
MLA layers only. Omit the override for automatic backend selection.

H20 (SM90) requires a FlashInfer build with SM90 MLA support.

```bash
--attention-config '{"backend_per_kind":{"mla_attention":"FLASHINFER_MLA_SPARSE_SM90"}}'
```

B300 (SM103) uses the Blackwell sparse MLA backend.

```bash
--attention-config '{"backend_per_kind":{"mla_attention":"FLASHINFER_MLA_SPARSE"}}'
```

Use `--exercise-csa` with the smoke script to cross the selection budget.
For backend comparisons, keep chunk size, prompt IDs, TP and PP fixed and
repeat with `FLASHMLA_SPARSE`. Check the resolved MLA backend in the worker
log and compare the first generated token and its log probability. To exercise
sparse attention even for short prefills, add `"sparse_mla_force_mqa": true`
at the top level of the attention config for both runs.

## Native chat with thinking disabled

For the Ling Max VL checkpoint, pass
`--chat-template examples/template_bailing_max.jinja` to `vllm serve`.
Select nonthinking mode on the individual chat request with
`"chat_template_kwargs": {"enable_thinking": false}`. For offline generation,
pass the same template text and kwargs to `LLM.chat`.

The template ends the nonthinking generation prompt at `</think>`. The
checkpoint template appends two LF tokens after that tag. On the H20-3e
greedy run these two extra tokens frequently led to a continuation of only
newlines. The response and the EOS token are generated by the model.

On the 94-layer H20-3e PP2×TP8 run, the same vLLM weights and kernels
scored 380/1,319 with the checkpoint template and 1,255/1,319 (95.15%)
with this template on GSM8K. The runs used the same 5-shot questions,
greedy decoding, decode CUDA Graphs, and a 32,768-token output limit.
The count of responses that hit the 256-consecutive-newline stop went
from 931 to zero. The tokenized inputs differed only in those two
trailing LF tokens across all 1,319 examples.

## Real-weight smoke run

Use a CUDA vLLM environment installed from this checkout. Choose TP/PP according
to the actual checkpoint size and available GPUs; the example does not imply
that a full Max checkpoint fits on one GPU.

```bash
.venv/bin/python examples/offline_inference/bailing_max_smoke.py \
  --model /path/to/ling-max \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-batched-tokens 1024 \
  --moe-backend marlin \
  --linear-backend marlin \
  --disable-flashinfer-autotune \
  --output /path/to/ling-max-smoke.json
```

Add `--trust-remote-code` if the checkpoint requires its custom configuration
class. Add `--exercise-csa` only for a real CSA checkpoint; this adds a prompt
longer than the selection budget and requires sufficient `max-model-len`.
For a VL checkpoint, `--image /path/to/image.png` adds an image request using
the model's native placeholder. A long mixed image/text case is still needed
in addition to this smoke check when qualifying sparse selection.
Outputs include token IDs and selected-token log probabilities for comparison
with a fixed SGLang reference. Finite output is a smoke check, not an accuracy
qualification.

For multi-node PP, launch the smoke script on each node with identical model
and execution options, adding `--nnodes 2 --pipeline-parallel-size 2`, a distinct
`--node-rank 0` or `--node-rank 1`, and a common reachable `--master-addr` and
`--master-port`. Rank 0 drives requests and writes outputs; rank 1 runs headless
workers. Set `VLLM_HOST_IP` to each node's reachable interface address. The
headless process may need to be stopped after rank 0 completes.
`VLLM_PP_LAYER_PARTITION=49,45` balances the 94-layer checkpoint's routed expert
weights more evenly than 47/47 because the first four layers are dense.
With non-split AttnRes, each stage sends the initialized bank rows and
the prefix for the next layer. It adds the pending residual to the hidden
states before sending, including when the PP boundary falls inside a block.

For latent MXFP4 routed experts with PowLU `m=3.5` on Blackwell, select
`--enable-expert-parallel --kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'`.
Use a DeepGEMM build for the serving Torch/CUDA environment that advertises
`powlu_3p5` in `deep_gemm.mega.FP8_FP4_ACTIVATIONS`. When the Theta build
has a different MQA API from the serving wheel, install its Python package
as `ling_powlu_deep_gemm` with private PyTorch operator registration and
hidden C++ symbols. Only the PowLU expert path imports this package; the
original DeepGEMM remains available to attention. The EP group uses static
linear expert placement across the attention TP groups of one PP stage. Each
DP engine routes its own batch, divided among its TP ranks. Routed outputs
are gathered within that TP group before the latent up projection. Shared
experts keep their existing TP reduction.

For two eight-GPU hosts, place one PP stage on each host. Set TP to 4 and DP
to 2 for attention, keeping EP at 8. When launching separate four-worker
process groups on a host, keep all eight GPUs visible and select each group's
four devices via `--device-ids`. The symmetric buffer uses host-consistent
CUDA ordinals across both groups. A budget of 8,192 batched tokens per DP
engine permits up to 16,384 tokens in aggregate.

## Local checks

```bash
.venv/bin/python -m pytest \
  --confcutdir=tests/model_executor \
  tests/model_executor/test_bailing_max.py -q
```

The portable tests cover the 94-layer schedule, depth-source aggregation,
PowLU, channel-wise pooling, chunk boundaries, causal selection, and learned
head weights. They do not replace GPU integration, checkpoint loading, or
model-level evaluation.

## Ling Max DSpark (experimental, text only)

The BF16 Ling MLA draft reads the mixed attention inputs of target layers
91, 92 and 93, before the input RMSNorm. It proposes five tokens per round.
This differs from the Flash draft, which consumes completed layer outputs.
Do not shift the Max capture indices by one.

Create a local view of the step 1408 bundle on both hosts. The helper reads
the bundle configuration, writes a draft configuration and symlinks the
safetensors file. Use a dedicated output directory. Keep the original mount
available for the entire run.

```bash
.venv/bin/python examples/offline_inference/prepare_ling_dspark.py \
    "$DRAFT_BUNDLE" "$PWD/ling-dspark"
```

On each eight-GPU host, set `TARGET`, `NODE_RANK` (0 or 1), `MASTER_ADDR`
and `VLLM_HOST_IP`. Set the NCCL interface for the cluster. This example
requires the Ling PowLU extension described above.

```bash
export VLLM_PP_LAYER_PARTITION=48,46
spec=$(printf '{"method":"dspark","model":"%s/ling-dspark","num_speculative_tokens":5,"moe_backend":"triton","kv_cache_dtype":"auto","attention_backend":"TRITON_MLA"}' "$PWD")
role=()
if [[ "$NODE_RANK" == 1 ]]; then role+=(--headless); fi
vllm serve "$TARGET" --served-model-name ling --trust-remote-code \
    --host 127.0.0.1 --port 31761 --dtype bfloat16 --language-model-only \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --enable-expert-parallel --distributed-executor-backend mp \
    --nnodes 2 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" \
    --master-port 32871 --max-model-len 32768 --max-num-seqs 32 \
    --max-num-batched-tokens 2048 --gpu-memory-utilization 0.93 \
    --enforce-eager --no-enable-prefix-caching \
    --kernel-config '{"moe_backend":"deep_gemm_mega_moe","enable_flashinfer_autotune":false}' \
    --attention-config '{"backend":"FLASHMLA_SPARSE"}' \
    --speculative-config "$spec" --generation-config vllm --seed 42 \
    --reasoning-parser ling3 --enable-auto-tool-choice --tool-call-parser ling3 \
    "${role[@]}"
```

The 32,768-token limit includes both prompt and generation. The draft reads
up to 2,048 preceding tokens plus its entire non-causal query block. The
target uses CSA and KDA. The last pipeline stage loads a replica of the
input embedding and shares the LM head with the draft. This path targets
static verification, eager execution and text inputs. Multimodal requests,
prefix reuse, adaptive verification and graph capture have not been validated.

Measure a drained request window using the differences of the Prometheus
counters `vllm:spec_decode_num_accepted_tokens_total` (A),
`vllm:spec_decode_num_draft_tokens_total` (T) and
`vllm:spec_decode_num_drafts_total` (R). Report A/T for token acceptance
and 1 + A/R for mean accepted length including the bonus. The ratio of
total emitted tokens to R may differ at request boundaries.

### FlashInfer KDA verification

On Blackwell SM10x, add `--additional-config '{"kda_spec_decode_backend":"flashinfer"}'`
to the DSpark command to opt into FlashInfer packed KDA for batches containing
only speculative verification rows. This path uses BF16 activations, the SD
convolution cache layout, width four, 128 channels per head, and a negative
safe-gate bound. It packs convolution and normalization weights once at load
time. Each verification position writes a separate recurrent state so the next
step can resume from the accepted prefix. The backend leaves the projection
GEMMs outside the fused operation.

The default is Triton. Mixed batches, prefill, single-token decode and unsupported
device or model configurations use the Triton path. Look for
`Ling KDA verify uses FlashInfer packed fused decode` in the worker log to check
that the fused path ran. This option does not change the CSA context limit.
