import sys
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path, engine_path):
    print(f"Membaca file ONNX dari: {onnx_path}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(0)
    config  = builder.create_builder_config()
    parser  = trt.OnnxParser(network, TRT_LOGGER)

    # FP16 check
    try:
        fp16_supported = builder.platform_has_fast_fp16
    except AttributeError:
        fp16_supported = False

    if fp16_supported:
        print("Akselerasi FP16 diaktifkan!")
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        print("FP16 tidak tersedia atau sudah dikelola engine secara otomatis.")

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024 * 1024 * 1024)

    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("ERROR: Gagal membaca ONNX.")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return None

    # ── Auto-detect shape dari tensor, bukan hardcode ───────────────────
    input_tensor = network.get_input(0)
    input_name   = input_tensor.name
    input_shape  = list(input_tensor.shape)   # e.g. [-1, 224, 224, 3]
    print(f"Input tensor: '{input_name}', shape ONNX: {input_shape}")

    BATCH_SIZE = 1
    input_shape[0] = BATCH_SIZE               # ganti dim dynamic (-1) → 1

    min_shape = tuple(input_shape)
    opt_shape = tuple(input_shape)
    max_shape = tuple(input_shape)

    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, min=min_shape, opt=opt_shape, max=max_shape)
    config.add_optimization_profile(profile)
    print(f"Optimization profile: min={min_shape}, opt={opt_shape}, max={max_shape}")
    # ────────────────────────────────────────────────────────────────────

    print("Mengkompilasi TensorRT Engine, harap tunggu...")

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("ERROR: build_serialized_network() mengembalikan None.")
        return None

    with open(engine_path, "wb") as f:
        f.write(engine_bytes)

    print(f"✅ Engine tersimpan di: {engine_path}")
    return engine_path


if __name__ == "__main__":
    onnx_file = sys.argv[1] if len(sys.argv) > 1 else "models/ResNet50_ArcFault_V6_1.onnx"
    engine_file = sys.argv[2] if len(sys.argv) > 2 else "models/ResNet50_ArcFault_V6_1.engine"
    build_engine(onnx_file, engine_file)