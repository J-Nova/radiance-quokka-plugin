# radiance-quokka-plugin

Out-of-tree Radiance architecture plugins for **Quokka-40B**
([`Maincode/Matilda-Quokka-1-40B`](https://huggingface.co/Maincode/Matilda-Quokka-1-40B)),
plus the conversion recipes, chat template, mock generator and container layer used to
build and serve an **IQ8R** export.

Nothing here touches Radiance's engine source: the plugins build against an installed
Radiance prefix (the stock `stilldeadcode/radiance:2.10.1` image ships one at
`/opt/radiance`), using the ABI headers and `RadAddPlugin.cmake` alone.

## What's in the box

| path | what |
|---|---|
| `arch/quokka_fp8/` | `quokka_fp8.so` — one multi-claim plugin serving Quokka-40B dense in block-scaled fp8 (`quokka`/`fp8_e4m3`) and rotated int8 (`quokka`/`w8a8_fwht128`); also claims bare `quokka` (bf16 weights on the fp8 graph). |
| `arch/quokka_bf16/` | `quokka_bf16.so` — bare `quokka` claim, bf16 weights and activations. |
| `recipes/quokka-40b-iq8r.recipe` | plain IQ8R RTN conversion recipe (no GPTQ, no calibration Hessians); `-rtn` is a rule-identical alias. |
| `chat-templates/quokka.jinja` | chat template (think on/off, `reasoning_effort`, tool calls). |
| `tools/mkquokkamock.py` | stdlib-only tiny Quokka-shaped mock checkpoint generator (≤1 GiB cap) for bring-up without the 74 GiB release. |
| `docker/Dockerfile` | multi-stage engine image: stock `stilldeadcode/radiance:2.10.1` + the compiled plugin `.so` files. |

### Model shape supported

Quokka-40B dense: `hidden_size` 5120, 96 layers, 24 full-attention layers every fourth
layer (3, 7, …, 95) with 24 Q / 4 KV heads at `head_dim` 256 and partial rotary 0.25
(`n_rot` 64), 72 gated-delta-net layers between; an f32 relay affine after layer 43
(`model.relay.weight` / `model.relay.bias`, replicated, `SHARD_NONE`); fused `attn_qg`
(q+gate), `ssm_inz` (q|k|v + z), `ssm_ab`, `ffn_gate_up`.

## Build

Against an installed Radiance prefix (kernel sources in `build/radiance_home/architectures/`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/radiance/prefix
ninja -C build -k 0
ls build/radiance_home/architectures/quokka_fp8.so
```

The Radiance prefix in the stock Docker image (`/opt/radiance`) has everything needed
(`include/radiance/...`, `lib/cmake/radiance/RadAddPlugin.cmake`); extract it from the
image or run the build inside the `docker/Dockerfile` builder stage.

## Convert

```sh
rad-convert /path/to/Matilda-Quokka-1-40B \
    --recipe recipes/quokka-40b-iq8r-rtn.recipe \
    --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
    --chat-template chat-templates/quokka.jinja \
    -o quokka-40b-iq8r-rtn.rad
```

The two `--set` flags select the `w8a8_fwht128` claim (`(quokka, w8a8_fwht128)`). The
result is a single `.rad` container (~38 GiB for the 40B model).

## Serve

A Radiance server with `RADIANCE_HOME` containing `quokka_fp8.so` under `architectures/`:

```yaml
# quokka.yaml
models:
  quokka-40b:
    model: /models/quokka-40b-iq8r-rtn.rad
    tp: 2
    max-model-len: 262144
    max-num-seqs: 4
    kv-cache-dtype: i8
server:
  port: 18325
```

```sh
radiance --config quokka.yaml
```

Or build and run the container image:

```sh
docker build -f docker/Dockerfile -t juupp/radiance:2.10.1-quokka .
```

The published image is [`juupp/radiance:2.10.1-quokka`](https://hub.docker.com/r/juupp/radiance).

The chat template supports thinking on/off (`enable_thinking`) and
`reasoning_effort` in `low`/`medium`/`xhigh`, and the tool-call format
(`tool_call` / `function=` / `parameter=`).

## Mock bring-up

```sh
python3 tools/mkquokkamock.py --out /tmp/quokka-mock   # tiny random checkpoint, 36 MB
rad-convert /tmp/quokka-mock --recipe recipes/quokka-40b-iq8r-rtn.recipe \
    --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
    --chat-template chat-templates/quokka.jinja -o /tmp/quokka-mock-rtn.rad
```

## License

Apache-2.0 (see `LICENSE`, `NOTICE`), matching Radiance.
