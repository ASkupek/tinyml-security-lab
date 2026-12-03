import numpy as np
import tensorflow as tf
from pathlib import Path

def representative_dataset(X_train):
    for sample in X_train[:100]:
        batch = sample[np.newaxis, :].astype(np.float32)
        yield [batch]

def export_keras_model(model, filename="model.keras"):
    model.save(filename)
    size = Path(filename).stat().st_size
    print(f"{filename}: {size} bytes ({size / 1024:.2f} KiB)")

def export_tflite_model(model, filename="model_float32.tflite"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    with open(filename, "wb") as file:
        file.write(tflite_model)
    size = Path(filename).stat().st_size
    print(f"{filename}: {size} bytes ({size / 1024:.2f} KiB)")

def export_int8_tflite_model(model, X_train,filename="model_int8.tflite"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(X_train)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    int8_model = converter.convert()
    
    with open(filename, "wb") as file:
        file.write(int8_model)
    size = Path(filename).stat().st_size
    print(f"{filename}: {size} bytes ({size / 1024:.2f} KiB)")