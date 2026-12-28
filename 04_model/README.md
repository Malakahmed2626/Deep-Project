# Stage 4: Model building and optimization

| | |
|---|---|
| **Team** | Nour Omar, Menna Walid |
| **Receives from** | [Stage 3: Preprocessing](../03_preprocessing/README.md) (Nour Ayman, Salma) |
| **Hands over to** | [Stage 5: Evaluation](../05_evaluation/README.md) (Malak, Menna Ayman) |

## Summary

We ran six experiments and changed the plan after each one based on the result. Training from scratch stopped at a validation macro-F1 of 0.637. Fine-tuning a pretrained **EfficientNet-B0** reached **0.830**, and we recommend it as the final model.

## What we received and checked

We received the resized images, the label mapping and the class weights. Before training, `01_setup_and_dataloaders.ipynb` confirmed that:

- the image count of every class in every set matches the data team's split
- the label mapping matches the one from preprocessing
- recomputing the class weights gives the same values

## Training setup

| Setting | From scratch | Pretrained |
|---|---|---|
| Experiments | 01 to 03 | 04 to 06 |
| Learning rate | 0.001 | 0.0003 |
| Epochs | 40 | 25 |
| Early stopping patience | 10 | 8 |
| Normalization | Our training images | ImageNet |

The same in all six: weighted cross-entropy loss, AdamW, weight decay 0.0001, cosine learning rate schedule, dropout 0.3, batch size 32, seed 42.

Before each full run we checked the output shape and the starting loss, and confirmed that the model could learn a single batch of 32 images.

## The six experiments

| # | Model | Parameters | Train accuracy | Val accuracy | Val macro-F1 |
|---|---|---:|---:|---:|---:|
| [01](experiments/exp01_baseline) | Simple CNN | 0.39 M | 62.0% | 61.2% | 0.602 |
| [02](experiments/exp02_wider) | Simple CNN, twice as wide | 1.56 M | 63.4% | 62.5% | 0.622 |
| [03](experiments/exp03_resnet_small) | Small ResNet | 2.80 M | 68.3% | 63.5% | **0.637** |
| [04](experiments/exp04_pretrained_resnet18) | ResNet18, pretrained | 11.18 M | 99.8% | 81.2% | 0.810 |
| [05](experiments/exp05_pretrained_strong_aug) | ResNet18, stronger augmentation | 11.18 M | 95.8% | 79.7% | 0.797 |
| [06](experiments/exp06_pretrained_effnet_b0) | **EfficientNet-B0, pretrained** | 4.02 M | 99.4% | 83.2% | **0.830** |

![Validation macro-F1 during training](../05_evaluation/figures/val_f1_curves.png)

## Why we ran each one

| # | Question | Answer | Decision |
|---|---|---|---|
| 01 | Does the pipeline work, and what is the baseline? | Yes, but the model underfits: train and validation accuracy are almost equal | Make the model larger |
| 02 | Was the model too small? | Only a small gain | Change the design |
| 03 | Do skip connections help? | Best model from scratch, but only 3.5 points above the baseline | Test whether training from scratch is the limit |
| 04 | Does a pretrained model do better? | Yes, 17 points higher, but it now overfits | Try stronger augmentation |
| 05 | Does stronger augmentation help? | Overfitting dropped, but the validation score did not improve | Go back to basic augmentation |
| 06 | Does another pretrained model do better? | Highest score, with about a third of ResNet18's parameters | Choose this model |

## What we hand over

| File or folder | Contents |
|---|---|
| `experiments/` | One folder per experiment: notebook, settings, epoch history, validation metrics, confusion matrix |
| `src/` | Shared code: data loading, model definitions, training |
| `notebooks/` | Setup notebook, and the general training notebook. The output saved in the second one is from experiment 06 |
| `CHANGELOG.md` | One line per experiment: what changed and the result |
| `dataset_stats.json` | Mean and standard deviation of our training images |

The notebooks inside `experiments/` contain the code only. The results of each run are in the files next to them. Full training checkpoints are not included because of their size.

## Notes for the next team

- Evaluate two finalists: **experiment 03** (best from scratch) and **experiment 06** (best overall).
- We did not use the test set for any decision. Please evaluate it once, at the end.
- Each experiment ran once with one seed, so differences of one or two points are not reliable. Experiments 04 and 06 are close. The gap between pretrained and from scratch is large enough to trust.
- We used AdamW throughout and one learning rate per model family. Other optimizers and loss functions were not compared.
