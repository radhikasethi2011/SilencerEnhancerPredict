# Reproduction notes

This shared research repository contains historical CNN training and prediction code with HDF5 data and model files.

`train.py` accepts a data file and a results directory. `predict.py` accepts a data file and a weights file. Both depend on the historical Keras environment and the model architecture under `examples/`.

```sh
python train.py /path/to/training.hdf5 /path/to/results
python predict.py /path/to/prediction.hdf5 /path/to/model_weights.hdf5
```

The original README's prediction example invokes `train.py`; use `predict.py` for inference. Match sequence length and class dimensions to the selected model before execution.

The audit validated notebook JSON and Python syntax. It did not rerun the scientific benchmark. Preserve original research credits and dataset terms.
