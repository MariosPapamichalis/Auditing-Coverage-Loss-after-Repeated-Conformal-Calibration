# CIFAR-100 DenseNet-40

Run `python prospective/cifar_inputs/prepare.py` from the extracted repository to retrieve the original CIFAR-100 DenseNet-40 test predictions. The downloader checks the pinned Git LFS digest before decoding the numeric arrays. A cached copy of the original pickle may be passed as `--cache FILE`. Only the 10,000 official test cases enter this experiment. The archive also contains a separate 5,000-case validation split, which is discarded.

The upstream repo documents the validation/test tuple order in [unpickle_probs.py](https://github.com/markus93/NN_calibration/blob/91f056361d65b972c9defd7193fe393f3018ebd5/scripts/utility/unpickle_probs.py). It identifies DenseNet-40 and the logits definition in [Readme.txt](https://github.com/markus93/NN_calibration/blob/91f056361d65b972c9defd7193fe393f3018ebd5/logits/Readme.txt).

The test labels match the earlier label-errors benchmark file row for row. DenseNet-40 classifies 7,000 of 10,000 correctly. Its top-one predictions agree with the earlier 69.29%-accurate classifier on 6,531 of those images. The classifier is distinct and the benchmark images are shared. The paired audit experiments use freshly drawn pools.
