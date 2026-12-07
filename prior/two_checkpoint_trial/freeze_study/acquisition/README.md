# Checkpoint sources

Neither checkpoint's prediction table was used previously in this project. The archived predictions use the canonical CIFAR-100 test and ImageNet-1K validation image universes. Those image universes overlap the earlier experiments.

- **CIFAR-100.** Use the archive at [SMART reproduction ResNet-50](https://huggingface.co/vimarsh/smart-repro-cifar100-resnet50/resolve/2d4c94ba49f6ba75fddef9db94b6bdbcdd40deb6/logits_test.npz). SHA-256 is `49edb1a3a10d4b0bc1568c243aa052a126106687aa4182c9e65e11fca78155b6`. The project source advertises a 45,000-example training set, a 5,000-example validation set and the 10,000 official test cases. The archive was downloaded before the protocol was frozen and not opened for analysis at that time.
- **ImageNet-1K.** Use the archived torchvision ViT-L/16 `IMAGENET1K_V1` predictions from [ViGeng's Hugging Face mirror](https://huggingface.co/datasets/ViGeng/prediction-datasets/tree/e08bd7a1b37e8fbf9916a141626f5a27027feb62/imagenet1k/val), with data-generation code in [ViGeng/predictions-on-datasets](https://github.com/ViGeng/predictions-on-datasets). The path, expected SHA-256 and shape are pinned in `prepare_vitl16.py`. The parser places the 50,000 unique validation identifiers in their canonical numeric order and checks that the source contains 50 rows per class, with finite logits. It does not calculate predicted accuracy, score choices, or audit outcomes. We independently obtained the frozen [GitHub release tarball](https://github.com/ViGeng/predictions-on-datasets/releases/download/v1.0.0/vit_l_16-IMAGENET1K_V1-imagenet1k.csv.tar.gz), SHA-256 `0bc165941f7cbfdb787fb56b1d7026489d7b4e88d68b8e5231256956b994f001`. The extracted CSV matches the decompressed Hugging Face mirror byte for byte. Both CSVs have SHA-256 `ae868335ffc02d2f8bc5a8202b0af402655c103fd2580c8aa2218a47ec96e5b4`. The mirror is an equivalent transport for the frozen checkpoint.

From the top-level project directory, run:

```sh
python freeze_study/acquisition/prepare_vitl16.py \
  --archive /tmp/conformal_fresh_inputs/imagenet_vitl16.csv.gz \
  --out /tmp/conformal_fresh_inputs/imagenet
```

The converter verifies an existing file or downloads it if absent. It writes `logits.npy`, `labels.npy`, and a provenance record containing all source and output hashes. The study uses logits and source true labels, with no inference or GPU requirement.
