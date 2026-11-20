fn main() {
    // sherpa-onnx is linked as a shared library (static linking clashes with
    // whisper.cpp's copy of the C++ standard library). Its .so files are
    // copied next to the binary; tell the loader to look there.
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
}
