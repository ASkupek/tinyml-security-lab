Here we will write basic dev notes so that everyone will understand the code.

# Generation of data
We are generating imple sin wave with some noise inide. In some of the waves we add an error which increase amplitude for one sample and then return to noisy sin wave.

We then split the data into train, validation and test dataset.

# Training of the network and export them
We then train the network and save it to a file.
We save keras model, tflite float32 and int8 tflite so basically quantizated network (usefull for models executed on the mcus).

## Initial results

In one validation run, the Conv1D model detected 62 of 71
anomalies and produced no false alarms. A simple threshold
baseline detected all 71 anomalies with 3 false alarms.

## Data limitations

- The signals are synthetic, not measurements from real machines.
- All signals use the same sine-wave frequency and amplitude.
- Anomalies are simulated as a spike in a single sample.
- The class distribution may not reflect real-world conditions.