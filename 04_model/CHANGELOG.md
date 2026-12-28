# Experiments changelog

| date | experiment | what changed | key config | val macro-F1 | val acc | best epoch |
|---|---|---|---|---|---|---|
| 2026-12-15 | exp01_baseline | SimpleCNN 4 blocks from scratch, weighted CE, aug=basic | simple_cnn, aug=basic, loss=ce_weighted, lr=0.001, wd=0.0001, bs=32, norm=dataset | 0.6019 | 0.6123 | 37 |
| 2026-12-15 | exp02_wider | widths x2: [64,128,256,512] (exp01 was underfitting) | simple_cnn, aug=basic, loss=ce_weighted, lr=0.001, wd=0.0001, bs=32, norm=dataset | 0.6217 | 0.6249 | 34 |
| 2026-12-15 | exp03_resnet_small | ResNetSmall from scratch (skip connections); exp02 wider SimpleCNN barely improved | resnet_small, aug=basic, loss=ce_weighted, lr=0.001, wd=0.0001, bs=32, norm=dataset | 0.6369 | 0.6351 | 36 |
| 2026-12-15 | exp04_pretrained_resnet18 | REFERENCE: ImageNet-pretrained ResNet18 full fine-tune (from-scratch models plateau ~0.62-0.64 F1) | pretrained, aug=basic, loss=ce_weighted, lr=0.0003, wd=0.0001, bs=32, norm=imagenet | 0.8097 | 0.8117 | 22 |
| 2026-12-15 | exp05_pretrained_strong_aug | exp04 + aug=strong to reduce overfitting (train 99.9% vs val 81%) | pretrained, aug=strong, loss=ce_weighted, lr=0.0003, wd=0.0001, bs=32, norm=imagenet | 0.7968 | 0.7975 | 20 |
| 2026-12-15 | exp06_pretrained_effnet_b0 | EfficientNet-B0 pretrained, aug=basic (exp05 strong aug gave no gain) | pretrained, aug=basic, loss=ce_weighted, lr=0.0003, wd=0.0001, bs=32, norm=imagenet | 0.8302 | 0.8322 | 22 |
