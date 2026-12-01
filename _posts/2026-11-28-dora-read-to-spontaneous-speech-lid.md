---
title: "DoRA Fine-Tuning for Spoken Language Identification: From Read to Spontaneous Filipino and Cebuano Speech"
date: 2026-11-28 00:00:00 +0000
last_modified_at: 2026-12-01 00:00:00 +0000
categories: [Project]
tags: [Python, PyTorch, Deep Learning, CNN, DoRA, Parameter-Efficient Fine-Tuning, Domain Shift, Speech, Language Identification]
math: true
description: "I took a small convolutional neural network that tells Filipino and Cebuano apart from audio, trained it on read speech, and adapted it to spontaneous speech using DoRA, a parameter-efficient fine-tuning method, instead of retraining the whole network. I ran six experiments over six random seeds and measured not only accuracy, but also trainable parameters, peak GPU memory, training time, and checkpoint size. This was my final project for CSCI 214: Pattern Recognition in my Data Science master’s program at Ateneo de Manila University."
---

I took a small **convolutional neural network** that tells Filipino and Cebuano apart from audio, trained it on read speech, and adapted it to **spontaneous** speech using **DoRA**, a parameter-efficient fine-tuning method, instead of retraining the whole network. I ran six experiments over six random seeds and measured not only accuracy, but also trainable parameters, peak GPU memory, training time, and checkpoint size. This was my final project for CSCI 214: Pattern Recognition in my Data Science master’s program at Ateneo de Manila University.

The headline result is that a classifier scoring a macro-F1 of **0.450** on spontaneous speech, barely above the **0.404** of always guessing the majority class, reached **0.966** after DoRA was applied to both its convolutional and linear layers, while training only **17.2%** of the adapted model’s parameters. However, adaptation did not reduce training time, and it reduced peak memory only for DoRA-FC. You can reach me at **karlchestergalapon77@gmail.com** if you have questions about the project, and the code is available on [GitHub](https://github.com/KGalapon/KGalapon.github.io).

I started with a few questions:

- How much macro-F1 does a Filipino/Cebuano classifier trained on read speech keep when it hears spontaneous speech?
- Can adapter-only DoRA training recover the lost performance, and how does it compare with full fine-tuning?
- Do fewer trainable parameters actually mean less memory, less time, and smaller checkpoints?

Most openly available Philippine speech is **read speech**: speakers read prepared sentences at a steady pace in quiet, controlled conditions. Deployed systems (e.g., voice assistants, captioning tools), however, must handle **spontaneous speech**, where the speaking rate varies and articulation is less careful. Labeled spontaneous Philippine speech is scarce. Thus, a practical option is to pretrain on abundant read speech and adapt to a small spontaneous set.

Training and deploying AI consumes a significant amount of electricity ([IEA, 2025](https://www.iea.org/reports/energy-and-ai)), so I wanted to ask whether **adaptation can be cheaper than retraining**. Fewer trainable parameters do not automatically imply less time, memory, or energy, because frozen operations still run and may still propagate gradients. I therefore used GPU memory, time, and checkpoint size as proxies for resource use. Adaptation also does not remove the cost of training the source model in the first place, which I report separately. And this is a small-scale illustrative experiment, not a statement about training LLMs in data centers.

## Datasets and Preprocessing

### FLEURS (Read Speech)

For the read speech, I used [FLEURS](https://huggingface.co/datasets/google/fleurs), specifically the `fil_ph` (Filipino) and `ceb_ph` (Cebuano) configurations, with their official splits of **5,145** training, **643** validation, and **1,505** test clips. FLEURS is released under a CC-BY-4.0 license, and its splits are speaker-isolated.

### UP-DSP PLD (Spontaneous Speech)

For the spontaneous speech, I used the spontaneous portion of the UP-DSP [Philippine Languages Database (PLD)](https://huggingface.co/datasets/sapinsapin/pld) for the same two languages. It has **523** training clips and **56** test clips. I held out **52** of the training clips as a validation set, leaving **471** for actual training, which gives a split of about 81%/9%/10%. This deviates from the usual 70/15/15 policy because the 523 and 56 clips are fixed by the corpus. PLD is licensed under CC-BY-NC-4.0, and I accessed both datasets on November 6, 2026 (revisions `3c6d971` for PLD and `70bb2c8` for FLEURS).

The domain shift between the two is real. They were collected independently, so they differ in speaking style (scripted vs. unscripted), recording conditions, speakers, and sample size. Both, however, support the same binary task with the same input representation.

The PLD test set is also imbalanced: **38** Cebuano clips and **18** Filipino clips. A classifier that always predicts Cebuano therefore scores an accuracy of $$0.6786 = 38/56$$ and a macro-F1 of $$0.4043$$. I report **macro-F1** as my primary metric and treat $$0.4043$$ as the floor. A run that scores exactly this value is predicting only the majority class.

### Preprocessing

Audio is converted to a **log-mel spectrogram** and fixed to a $$1 \times 128 \times 313$$ tensor (128 mel frequency bins, 313 time frames). I used a sampling rate of $$16000$$ Hz, cut the audio off at **10 seconds**, and zero-padded anything shorter. These are fixed transformations, not learned ones. Labels are Filipino $$= 0$$ and Cebuano $$= 1$$ in both datasets.

![plot](/assets/Media/DoRA_Read_to_Spontaneous_LID/spectrogram.png)

Above is the log-mel spectrogram of one 10-second recording. The bright, stacked bands are voiced speech, and the dark gaps are pauses between phrases.

## CNN Classifier and Source Training

I deliberately used a small CNN so that full fine-tuning, adapter-only fine-tuning, and every resource measurement could be repeated across six seeds on a single laptop GPU (an RTX 3050 Ti with 4 GB of VRAM). The network is three convolution + ReLU blocks, the first two followed by max-pooling and the third by adaptive average pooling, then a flatten, and one fully connected layer that outputs two logits. It is trained with cross-entropy and has **100,866** parameters.

| Layer                                | Output shape | Parameters  |
| ------------------------------------ | ------------ | ----------- |
| Input log-mel                        | 1×128×313    | -           |
| Conv1 (32) + ReLU + MaxPool          | 32×64×156    | 320         |
| Conv2 (64) + ReLU + MaxPool          | 64×32×78     | 18,496      |
| Conv3 (128) + ReLU + AdaptiveAvgPool | 128×4×8      | 73,856      |
| Flatten                              | 4096         | -           |
| FC (logits)                          | 2            | 8,194       |
| **Total**                            |              | **100,866** |

All convolutions use $$3 \times 3$$ kernels with padding $$1$$. There are no normalization layers and no dropout, so these four layers account for every parameter.

For each seed, I first trained the CNN on FLEURS using **Adam** (learning rate $$3 \times 10^{-4}$$, batch size 64, at most 50 epochs). I applied spectrogram masking during training, zeroing 24 random frequency bins and 40 random time frames, so that the model cannot rely on any single frequency region or time segment. I also used early stopping with a patience of 10 on validation macro-F1 and kept the best checkpoint. The six resulting source models reach a macro-F1 of $$0.721 \pm 0.070$$ on the FLEURS test set (accuracy $$0.733 \pm 0.076$$).

## DoRA Adapters

**LoRA** freezes a pretrained weight matrix $$W_0$$ and learns only a low-rank update $$\Delta W = BA$$. **DoRA** ([Liu et al., 2024](https://arxiv.org/abs/2402.09353)) goes one step further by splitting the weight into a **magnitude** and a **direction**, motivated by the observation that fine-tuning adjusts the two somewhat independently. A trainable magnitude vector $$m$$ is combined with a direction matrix formed from the frozen weight plus a low-rank update:

$$W' = m \odot \frac{W_0 + \frac{\alpha}{r}BA}{\left\lVert W_0 + \frac{\alpha}{r}BA \right\rVert_c}$$

Here $$A$$ and $$B$$ are the low-rank matrices with rank $$r$$, $$\alpha$$ is a scaling constant, and $$\lVert \cdot \rVert_c$$ is the per-output-row norm. Unlike LoRA, DoRA also trains the magnitude $$m$$, so the low-rank update only has to learn the change in direction. Following the practical implementation of the paper, I detach the norm from the gradient graph. I also keep $$B$$ initialized to zero and $$m$$ initialized to the row norms of $$W_0$$, which means the adapted layer equals the original layer at initialization. I used rank $$r = 4$$ and $$\alpha = 8$$ (a scale of $$2$$) for every adapted layer.

The original DoRA paper evaluates large language and vision-language models, and its formulation applies most directly to fully connected layers. To adapt convolutions, I flatten each convolution kernel into a matrix with one row per output channel and $$C_{\text{in}} \cdot k \cdot k$$ columns, and then apply the same update. This is my own extension, so the results here are a controlled comparison and not a reproduction of the original paper.

Before inserting any adapters, every original weight and bias is frozen:

```python
model.requires_grad_(False)
```

The adapted weight $$W'$$ is recomputed from $$W_0$$, $$A$$, $$B$$, and $$m$$ at every forward pass, so the loss is still differentiable with respect to the adapter parameters even though $$W_0$$ is frozen. For a layer with fan-in $$d_{in}$$ and fan-out $$d_{out}$$, an adapter has $$r \cdot d_{in}$$ parameters in $$A$$, $$d_{out} \cdot r$$ in $$B$$, and $$d_{out}$$ in $$m$$. For the classification layer ($$4096 \to 2$$), that is $$16{,}384 + 8 + 2 = 16{,}394$$ parameters.

I built three adapter-only branches. **DoRA-FC** adapts only the linear layer (16,394 trainable parameters), **DoRA-Conv** adapts only the three convolutions (4,612), and **DoRA-Both** adapts all four layers (21,006). An adapter on the classification head is about 3.5 times larger than on all three convolutions combined, because the head has 4,096 inputs.

### Experiments and Training Protocol

Each seed’s source checkpoint is copied into every branch, and each branch is compared against three baselines:

| ID | Method                          | Description                                                         |
| --- | ------------------------------- | ------------------------------------------------------------------- |
| B1 | Source, no adaptation           | FLEURS-trained CNN evaluated directly on the PLD test set           |
| B2 | Scratch on PLD                  | Same CNN trained from random initialization on PLD train            |
| B3 | Full fine-tuning                | All 100,866 parameters updated, starting from the source checkpoint |
| -  | DoRA-FC / DoRA-Conv / DoRA-Both | Adapter-only training as described above                            |

All PLD branches use the same train/validation split, a batch size of 16, a learning rate of $$10^{-2}$$, 60 epochs (1,800 optimizer steps), no augmentation, and the same hardware. There is no early stopping and no hyperparameter search: one configuration per method. The checkpoint at the final epoch is the one evaluated on the test set. I ran six seeds (42, 8, 6, 39, 72, 86), and every run is reported. None was discarded.

## Results

### Domain Shift

The six source models average a macro-F1 of $$0.721$$ on FLEURS but only **0.450** on spontaneous speech, which is very close to the $$0.404$$ floor. Their accuracy of $$0.485$$ is even lower than the $$0.679$$ a majority guesser would get. This means a model trained only on read speech does not transfer to spontaneous speech.

### Main Results

Test performance on the 56-clip PLD spontaneous test set, mean ± sample standard deviation over six seeds. Majority-class prediction gives an accuracy of $$0.679$$ and a macro-F1 of $$0.404$$.

| Method                                | Macro-F1          | Accuracy          |
| ------------------------------------- | ----------------- | ----------------- |
| B1: Source model, no adaptation       | 0.450 ± 0.032     | 0.485 ± 0.050     |
| B2: Full training on PLD from scratch | 0.459 ± 0.134     | 0.690 ± 0.029     |
| B3: Full fine-tuning from source      | 0.695 ± 0.319     | 0.833 ± 0.170     |
| DoRA on FC layer only                 | 0.567 ± 0.025     | 0.598 ± 0.027     |
| DoRA on Conv layers only              | 0.924 ± 0.132     | 0.929 ± 0.126     |
| **DoRA on Conv + FC**                 | **0.966 ± 0.045** | **0.970 ± 0.040** |

Per-seed macro-F1 values behind those means (values of $$0.404$$ are majority-class collapses):

| Seed     | FLEURS | B1    | B2    | B3    | DoRA-FC | DoRA-Conv | DoRA-Both |
| -------- | ------ | ----- | ----- | ----- | ------- | --------- | --------- |
| 42       | 0.757  | 0.481 | 0.404 | 1.000 | 0.594   | 1.000     | 0.899     |
| 8        | 0.624  | 0.447 | 0.404 | 0.404 | 0.572   | 1.000     | 0.979     |
| 6        | 0.787  | 0.469 | 0.733 | 1.000 | 0.563   | 1.000     | 1.000     |
| 39       | 0.666  | 0.442 | 0.404 | 0.404 | 0.589   | 0.922     | 1.000     |
| 72       | 0.697  | 0.469 | 0.404 | 0.404 | 0.563   | 0.958     | 1.000     |
| 86       | 0.796  | 0.392 | 0.404 | 0.958 | 0.524   | 0.663     | 0.920     |
| **Mean** | 0.721  | 0.450 | 0.459 | 0.695 | 0.567   | 0.924     | 0.966     |
| **SD**   | 0.070  | 0.032 | 0.134 | 0.319 | 0.025   | 0.132     | 0.045     |

### Full Fine-Tuning and Scratch Training

In 3 of 6 seeds (8, 39, 72), full fine-tuning never moved off majority-class prediction. Validation macro-F1 stayed at $$0.373$$ for all 60 epochs and test macro-F1 was exactly $$0.4043$$. The other three seeds reached $$1.000$$, $$1.000$$, and $$0.958$$. Scratch training collapsed in 5 of 6 seeds, and only seed 6 trained (reaching $$0.733$$). These failed runs are included in every mean, which explains the large standard deviation of $$0.319$$ for B3. A learning rate of $$10^{-2}$$ may be too aggressive for updating all 100,866 weights on such a small dataset, but I did not test this.

The confusion matrices for seed 39 are shown below (rows are the true class, columns the predicted class):

![plot](/assets/Media/DoRA_Read_to_Spontaneous_LID/seed_39_confusion.png)

B2 and B3 predict Cebuano for all 56 clips, which is the majority-class collapse, and the unadapted source model is close to chance on both classes. DoRA-FC shows the opposite bias. It predicts Filipino for 39 of 56 clips and misclassifies 22 of the 38 Cebuano clips. DoRA-Conv’s only errors are 4 Cebuano clips predicted as Filipino, and DoRA-Both makes no errors. I only show seed 39 here, so treat it as an illustration and not a summary of all runs.

### Adapter-Only Training

No DoRA run collapsed to the majority class. DoRA-FC improved only modestly ($$0.567$$) despite having more trainable parameters (16,394) than DoRA-Conv (4,612). This suggests that the shift lives mainly in the acoustic features extracted from the spectrogram and not in the classification head. Adapting the convolutions gave the biggest gain, although DoRA-Conv had one weak seed (86: $$0.663$$). Adding FC adapters on top raised the mean from $$0.924$$ to $$0.966$$ and cut the standard deviation from $$0.132$$ to $$0.045$$.

### Full Fine-Tuning Versus DoRA

However, stability is not the same as accuracy. On the three seeds where full fine-tuning did not collapse (42, 6, 86), it scored $$1.000$$, $$1.000$$, and $$0.958$$, which matches or exceeds DoRA-Both’s $$0.899$$, $$1.000$$, and $$0.920$$ on the same seeds. Thus, the higher DoRA mean comes from stability under a fixed learning rate, not from higher peak accuracy. DoRA approximately matched the successful full fine-tuning runs without any of the collapses, but it did not outperform full fine-tuning.

DoRA was more stable, not better.

### Training Curves

![plot](/assets/Media/DoRA_Read_to_Spontaneous_LID/loss_curves_all_seeds.png)

Each panel above shows training loss (blue) and validation loss (orange) for one method, with thin lines for individual seeds, a bold line for the mean, and a band of ±1 standard deviation. The B1 panel is different from the rest. The source model is never trained on PLD, so its curves come from the FLEURS pretraining run (stopped early after 18 to 26 epochs). The other five panels cover the 60 PLD epochs, with validation loss computed on the 52 held-out PLD clips.

The source curves show how quickly the read-speech model overfits. Training loss falls steadily from about 0.63 to 0.17, but validation loss is noisy and drifts upward after roughly epoch 12, with single seeds spiking above 1.75. This suggests that even within read speech, the model fits its training speakers better than it generalizes to new ones. However, early stopping tracked validation macro-F1 and not validation loss, so the kept checkpoints were chosen on a different signal from the one plotted here.

The baseline panels make the collapses visible. In B2 and B3, the seeds that collapsed sit on a flat line near 0.68 in both training and validation loss for all 60 epochs, which is roughly what a model that only outputs the class prior would score. The seeds that did train break away from it: seed 6 in B2 drops to a loss near 0.4, and the three successful B3 seeds fall close to zero. Both baselines also start with a very large first-epoch loss (up to about 1.2 for B2 and 3.4 for B3), consistent with a learning rate of $$10^{-2}$$ being aggressive, especially when every weight is trainable. Thus, the mean curves for B2 and B3, which end near 0.63 and 0.36, average a flat line with a few real trajectories and do not describe any single run.

The DoRA panels look different. No seed stays on the flat line, which matches the absence of collapses in the table. DoRA-FC drops quickly to about 0.6 within five epochs and then barely moves, ending near 0.55 in training loss and 0.57 in validation loss, which fits the earlier suggestion that the shift lives in the convolutional features and not in the head. DoRA-Conv and DoRA-Both are slower. Some seeds stay near 0.65 for the first 8 to 16 epochs and then drop abruptly, while others decline gradually, so the smooth mean hides a wide band. By epoch 60 the mean training loss is about 0.15 for DoRA-Conv and 0.07 for DoRA-Both, and one DoRA-Conv seed is still near 0.46, probably the weak seed 86. Neither mean has clearly flattened (DoRA-Both is still falling and DoRA-Conv is only starting to level off), so 60 epochs may have cut some seeds short, although I did not test this.

Validation loss also tracks training loss closely in these two branches (within about 0.15 for the means), unlike in B1, so I see no sign of overfitting within PLD. However, because I split PLD randomly and not by speaker, a small gap is also what speaker leakage would produce, and the curves cannot separate the two. The successful B3 seeds also reach near-zero training loss well before either DoRA branch does, which fits the earlier finding that DoRA matched but did not beat full fine-tuning.

DoRA was slower, but it never stalled.

## Parameter and Resource Costs

Parameter counts are exact. Peak memory is the maximum logged `max_memory_allocated` over epochs, adaptation time is the sum of the logged per-epoch times over 60 epochs (mean ± SD over six seeds), and checkpoint sizes are computed from parameter counts at 4 bytes per float32 value (not measured on disk).

| Method           | Trainable (% of total) | Reduction vs. full | Peak mem (MB) | Time (s)  | Adapter-only file (KiB) | Adapter + base (KiB) |
| ---------------- | ---------------------- | ------------------ | ------------- | --------- | ----------------------- | -------------------- |
| Full fine-tuning | 100,866 (100%)         | -                  | 293           | 851 ± 19  | n/a                     | 394.0                |
| DoRA-FC          | 16,394 (14.0%)         | 83.7%              | 183           | 966 ± 36  | 64.0                    | 458.0                |
| DoRA-Conv        | 4,612 (4.4%)           | 95.4%              | 293           | 1009 ± 21 | 18.0                    | 412.0                |
| DoRA-Both        | 21,006 (17.2%)         | 79.2%              | 293           | 961 ± 54  | 82.1                    | 476.1                |

Trainable parameters fell by 79 to 95% relative to full fine-tuning, and the smallest adapter (DoRA-Conv, 4,612 parameters) also had the second-best mean macro-F1. Peak memory, however, fell only for DoRA-FC (183 MB vs. 293 MB, about 37% less). This is because the backward pass stops at the linear layer, so no activation gradients or optimizer state are needed for the frozen convolutional stack. DoRA-Conv and DoRA-Both showed no saving, since gradients must still flow back through the frozen linear layer and the later convolutions to reach Conv1.

Adaptation was 13 to 19% slower than full fine-tuning even though 79 to 95% fewer parameters were trained, likely because the adapted weight is rebuilt from $$W_0$$, $$A$$, $$B$$, and $$m$$ at every forward pass. For storage, the adapter-only files are only 4.6 to 20.8% of the full checkpoint, but using them requires the frozen base checkpoint. And so the stored total for an adapted model (412 to 476 KiB) is larger than a fully fine-tuned checkpoint (394.0 KiB). Adapter-only files only pay off if one base model serves many target domains.

Training the six FLEURS source models took $$1{,}937 \pm 282$$ seconds per seed (18 to 26 epochs at about 86 seconds per epoch) with a peak logged GPU memory of 1,099 MB. Every branch shares this cost, and it is not included in the adaptation times. These numbers come from one run per seed on a laptop GPU, so the small time differences between branches (seed-to-seed SD of 11 to 54 seconds) should be treated cautiously. Memory is the peak *allocated* by PyTorch’s allocator, not reserved or system-level memory.

In summary, adaptation was cheaper in trainable parameters, cheaper in memory only when the convolutions were frozen, and not cheaper in time or total storage.

## Limitations

First, full fine-tuning and DoRA were not tuned equally. All methods used the same learning rate ($$10^{-2}$$) with no search. That value gave stable training for every adapter run but made full fine-tuning collapse in half of the seeds. A tuned learning rate (e.g., $$10^{-3}$$ or $$10^{-4}$$) might remove the collapses and let full fine-tuning match or exceed DoRA. Thus, I cannot claim that DoRA beats a tuned full fine-tuning baseline.

Second, my PLD split is not group-aware. Speaker IDs are available, but I split the clips randomly, so speakers may appear in both the train and test sets (FLEURS, in contrast, is speaker-isolated). Speaker identity may therefore be partly learnable from the training clips, which can inflate test macro-F1, including the many perfect $$1.000$$ scores. The 52 validation clips come from the same pool, so they have the same overlap. This means I cannot separate speaker memorization from genuine adaptation to speaking style.

Third, the test set has only 56 clips and I used six seeds, and several runs hit the ceiling. I make no claim of statistical significance for any difference. I also did not use PLD validation macro-F1 to select checkpoints: every PLD branch keeps the last epoch, and the validation score was only logged. Finally, this is a small model on a single language pair, so the results may not carry over to larger models or other languages.

## Points for Improvement and Future Direction

Of course, this is a small-scale study with several limitations. The most important next step is to give full fine-tuning the same tuning budget as the adapters, by sweeping its learning rate before comparing the two. A second, related fix is to sweep DoRA’s rank and $$\alpha$$, which I fixed at $$4$$ and $$8$$. Since the smallest adapter performed second best, a different rank may shift the trade-off between accuracy and size. The loss curves suggest a third: because the DoRA-Both mean loss is still falling at epoch 60, a longer schedule, or checkpoint selection on validation macro-F1, is worth testing. Beyond these, I need speaker-grouped splits and a larger spontaneous test set before saying anything about style adaptation versus speaker memorization. Larger models and other Philippine language pairs would then test whether any of this holds beyond a 100,866-parameter CNN.

Nevertheless, I am quite proud of this project. It answered the original questions I had, and I certainly grew along the way. Some important learnings were:

- adapting **convolutional layers** with DoRA by flattening kernels into matrices
- freezing a pretrained network and tracking **trainable parameters**, **peak GPU memory**, and **wall-clock time** for every run
- turning audio into **log-mel spectrograms** with **masking augmentation** for CNN classification
- diagnosing **majority-class collapse** through confusion matrices, per-class precision and recall, and the macro-F1 floor
- designing a comparison across **multiple seeds** and being honest about **speaker leakage**

It also reinforced my skills in **PyTorch** and **experimental design**.

Thank you for reading!
