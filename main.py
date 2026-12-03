import numpy as np
from examples.plot_samples import plot_samples
from src.tinyml_security_lab.data import generate_sample
from src.tinyml_security_lab.export import export_keras_model, export_tflite_model, export_int8_tflite_model
from src.tinyml_security_lab.splitting import split_dataset
import tensorflow as tf

from src.tinyml_security_lab.train import build_and_train_model

LOAD_MODEL = False

def main():
    # Parameters for the sine generators
    seed = 42
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    freq = 1.0  # Frequency of the first sine wave generator
    amplitude = 1.0  # Amplitude of the first sine wave generator

    # Parameters for the waveform and noise
    duration = 1.0  # Duration of the waveform in seconds
    sampling_rate = 128  # Number of samples per second
    noise_amplitude = 0.2  # Amplitude of the random noise

    waveforms = []
    labels = []
    # Generate the dataset with normal and anomalous samples
    for i in range(0,1000):
        anomaly = rng.choice([True, False])
        # Generate the waveform
        waveform, label = generate_sample(freq=freq, amplitude=amplitude, duration=duration, sampling_rate=sampling_rate, rng=rng, anomaly=anomaly, noise_amplitude=noise_amplitude)
        waveforms.append(waveform)
        labels.append(label)


    counts = np.bincount(labels, minlength=2)
    print(f"Normal with noise only: {counts[0]}, with anomaly: {counts[1]}")


    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(waveforms=waveforms, labels=labels, seed=seed)
    # Plot the first waveform sample
    # plot_samples(waveforms[0], sampling_rate)

    if not LOAD_MODEL:
        model = build_and_train_model(X_train, y_train, X_val, y_val)
        export_keras_model(model, filename="model.keras")
        export_tflite_model(model, filename="model_float32.tflite")
        export_int8_tflite_model(model, X_train, filename="model_int8.tflite")

    else:
        # Load the saved Keras model and evaluate it on the test set
        model = tf.keras.models.load_model("model.keras")
        model.evaluate(np.array(X_val), np.array(y_val))
        # print(y_val[:5])
        prediction = model.predict(X_val[:5], verbose=0)

        # Load the tflite model and allocate tensors
        interpreter = tf.lite.Interpreter(model_path="model_float32.tflite")
        interpreter.allocate_tensors()

        # Get input and output details for the interpreter
        input_info = interpreter.get_input_details()[0]
        print(f"Input info: {input_info}")
        output_info = interpreter.get_output_details()[0]
        print(f"Output info: {output_info}")

        for sample in X_val[:5]:
            # Add dimension for batch: (128,) → (1, 128).
            batch = sample[np.newaxis, :].astype(np.float32)
            # Predict using the keras model
            keras_prediction = model.predict(batch, verbose=0)

            # Predict using the tflite model
            interpreter.set_tensor(input_info["index"], batch)
            interpreter.invoke()
            # Get the prediction from the tflite model
            tflite_prediction = interpreter.get_tensor(output_info["index"])
            # Print the predictions for comparison
            print("Keras:", keras_prediction[0, 0],
                "TFLite:", tflite_prediction[0, 0])

        # Load the int8 tflite model and allocate tensors
        int8_interpreter = tf.lite.Interpreter(model_path="model_int8.tflite")
        int8_interpreter.allocate_tensors()
        # Get input and output details for the int8 interpreter
        int8_input = int8_interpreter.get_input_details()[0]
        int8_output = int8_interpreter.get_output_details()[0]

        print("Input:", int8_input)
        print("Output:", int8_output)
        # Prepare a single sample for int8 prediction
        sample = X_val[0][np.newaxis, :].astype(np.float32)

        # Get quantization parameters for input and output tensors
        input_scale, input_zero = int8_input["quantization"]
        output_scale, output_zero = int8_output["quantization"]

        # Quantize the input sample
        quantized = np.rint(sample / input_scale + input_zero)
        quantized = np.clip(quantized, -128, 127).astype(np.int8)

        int8_interpreter.set_tensor(int8_input["index"], quantized)
        int8_interpreter.invoke()

        # Get the output from the int8 interpreter and dequantize it
        output = int8_interpreter.get_tensor(int8_output["index"])
        prediction = (output.astype(np.float32) - output_zero) * output_scale

        # Predict using the keras model for comparison
        keras_prediction = model.predict(sample, verbose=0)

        print("Keras:", keras_prediction[0, 0])
        print("INT8:", prediction[0, 0])

if __name__ == "__main__":
    main()