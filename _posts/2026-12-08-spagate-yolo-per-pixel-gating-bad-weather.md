---
title: "SpaGate-YOLO: Per-Pixel Spatial Gating of Classical Image Operators for Object Detection in Bad Weather"
date: 2026-12-08 00:00:00 +0800
categories: [Project]
tags: [Python, PyTorch, Computer Vision, Object Detection, YOLO, Image Enhancement, Adverse Weather, Interpretability]
authors: [karl, miguel, val]
math: true
featured: 1
image:
  path: /assets/Media/SpaGate_YOLO/hero.png
  alt: Detections of YOLOv8n, GDIP-YOLO, and SpaGate-YOLO on foggy VOC, RTTS, and XWOD fog images
---

*Built jointly by Karl Chester Galapon ([GitHub](https://github.com/KGalapon), [LinkedIn](https://www.linkedin.com/in/karl-chester-galapon-006625342/), [Blog](https://kgalapon.github.io/)), Miguel Antonio Germar ([GitHub](https://github.com/MiguelAHG), [LinkedIn](https://www.linkedin.com/in/migs-germar/), [Blog](https://miguelahg.github.io/migs-germar-data-science-blog/)), and Val Allen Eltagonde ([GitHub](https://github.com/eltgnd), [LinkedIn](https://www.linkedin.com/in/val-eltagonde), [Blog](https://eltgnd.github.io/))*

![One foggy image through SpaGate-YOLO (the operator outputs are illustrative reconstructions)](/assets/Media/SpaGate_YOLO/pipeline.png)
_One foggy image through SpaGate-YOLO (the operator outputs are illustrative reconstructions)_

We built **SpaGate-YOLO**, an image enhancement module that sits in front of a frozen **YOLOv8n** object detector and cleans up foggy and extreme-weather images before detection. It runs six classical image operators in parallel and blends them using a separate **per-pixel gate** for each operator, with only **197,143** trainable parameters. We compared it with **GDIP**, an existing method that blends its operators using one global gate per operator, using the same detector, loss, and training recipe. This was our final project for MATH 282.1 (Computer Vision) in the M Data Science program at Ateneo de Manila University.

**This post describes a tentative version of the project.** Given the limited time in the semester, every configuration was trained only once, and the training setup was shared between SpaGate and GDIP instead of being improved for each. We intend to improve the training setup for GDIP and to run multiple seeds for every experiment, so the numbers below may change.

The main result is that, when trained on PASCAL VOC with synthetic fog, SpaGate-YOLO matches GDIP (mAP50 of **0.8443** against **0.8424** on foggy VOC) while using about **686 times** fewer trainable parameters (197,143 against 135.3 million). When real extreme-weather images are added to training, it outperforms GDIP on real hazy images (**0.5884** against **0.5672**) and on pooled extreme-weather test images (**0.4658** against **0.4483**), without losing accuracy on clean images. It also trains about **2.1 to 2.2 times** faster per epoch than GDIP and uses about **38%** less peak GPU memory. However, every configuration was trained only once, so small differences should be treated with caution. Questions about the project can be sent to **karlchestergalapon77@gmail.com**, and the code is available on [GitHub](https://github.com/KGalapon/SpaGate-Computer-Vision-Final-Project).

The project started with a few questions:

- Does converting GDIP's scalar gates into per-pixel spatial gates improve image preprocessing for YOLO object detection, while shrinking the encoder and parameter learner (and the parameter count of the entire model as a whole)?
- Are the learned per-pixel gates informative? Do they discriminate between interpretable regions in the images, and do they tell us which filters are applied where?

Object detection is a key component of autonomous driving, but most detectors are trained on images captured under ideal conditions, and they often fail to generalize to bad weather. Haze and fog lower contrast and color fidelity, and objects can become partially or fully hidden, leading to missed detections. In our setting, a COCO-pretrained YOLOv8n with five traffic classes (person, car, bus, bicycle, motorcycle) reaches an mAP50 of **0.8783** on clean PASCAL VOC test images, but only **0.7277** on the same images with synthetic fog and **0.5479** on RTTS, a set of real hazy images. In the Philippines, the southwest monsoon brings frequent rain to the western parts of Luzon and the Visayas each rainy season ([DOST-PAGASA, 2026](https://pubfiles.pagasa.dost.gov.ph/pagasaweb/files/piias/press_release/6a2142367fd7b_2026_June-Onset-of-the-Rainy-Season-v2-OS.pdf)), along with flooding. This motivates object detection pipelines that hold up in these conditions.

## Image Enhancement Before Detection

One way to improve the pipeline without retraining the detector is to freeze it and place a learnable image enhancement module in front of it, trained using the detector's own loss. **IA-YOLO** predicts the parameters of a chain of differentiable filters from a small CNN. **GDIP** ([Kalwar et al., 2023](https://arxiv.org/abs/2209.14922)) runs seven operators in parallel and blends them using one learned gate per operator. **ERUP-YOLO** ([Ogino et al., 2025](https://arxiv.org/abs/2411.02799)) generalizes the operators themselves, with a Bézier tone curve and learnable local kernels. We used GDIP as our baseline because it outperforms IA-YOLO on real hazy images (42.42 against 37.08 mAP50 on RTTS) and its code is public, unlike that of ERUP-YOLO.

GDIP has two limitations. First, each image receives one scalar gate per operator, so the same mixture of operators is applied to every region of the image, such as sky, roads, and vehicles. We posit that different regions may benefit from different mixtures because haze is usually thicker over distant objects than over nearby ones, and other bad weather artifacts may not be uniform across an image. Second, the authors' released implementation predicts its gates from a VGG16 encoder with **135.3M** trainable parameters, which is much larger than the 62M-parameter YOLOv3 detector it was paired with.

SpaGate-YOLO keeps the parallel, gated design of GDIP but replaces the scalar gates with a **per-pixel gate** for each operator, uses a different set of operators, and has a small encoder.

## SpaGate-YOLO

### Architecture

![SpaGate-YOLO architecture](/assets/Media/SpaGate_YOLO/architecture.png){: width="600" }

Above is the SpaGate-YOLO pipeline. Blue blocks are trained, green blocks are the six image enhancement operators, and gray blocks are fixed. Each input is a $$416 \times 416$$ letterboxed RGB image $$x$$. The **encoder** resizes it to $$256 \times 256$$ and applies five $$3 \times 3$$ stride-2 convolutions, followed by global average pooling and a linear layer, to produce a 64-dimensional embedding $$e$$. The **parameter maker** then uses $$e$$ to predict the settings of each operator, through one linear head per operator. Each head is initialized so that its operator starts approximately as the identity ($$T_i(x) = x$$). All resizing uses bilinear interpolation.

### Operators

The six operators are applied to $$x$$ in parallel. The first two follow ERUP-YOLO, and the others are classical dehazing and enhancement operators:

| Operator                  | What it does                                                                                                                                                                   | Learned values                                      |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------- |
| Tone curve                | Remaps each color channel with a monotone piecewise-linear curve with 11 segments                                                                                              | 33                                                  |
| Learnable kernels         | Filters each channel with two learnable $$9 \times 9$$ kernels, one acting as a local contrast gain and the other as a blur or sharpen term                                    | 486                                                 |
| Dark-channel defogging    | Estimates the airlight and transmission of the haze model from the dark channel (the minimum over color channels in a $$15 \times 15$$ window), then recovers the clear scene | 1 (haze removal strength $$\omega$$)                |
| Gaussian high-pass filter | Filters the log luminance in the frequency domain, scaling slow illumination changes and edges/detail differently                                                              | 3                                                   |
| Histogram equalization    | Replaces the luminance by its own cumulative distribution to spread brightness evenly                                                                                          | 0                                                   |
| AOD-style dehazing filter | A small multi-scale CNN predicts a per-pixel factor that dehazes the image in one step                                                                                         | 11 from the parameter maker, plus a 10,971-parameter CNN |

Because each operator is differentiable, the detection loss reaches the encoder, the parameter maker, and the AOD network through the operators, and it reaches the gates through the blend described below.

### Per-Pixel Gates and Blending

Each operator has its own gate network. Its input is the image $$x$$, the operator's output $$T_i(x)$$, and their difference $$T_i(x) - x$$ at half resolution. Three $$3 \times 3$$ convolutions (16 channels) follow, scaled and shifted by the embedding $$e$$ through FiLM, and an output convolution gives one logit $$z$$ per pixel. The gate is $$g_i = \sigma(4\tanh(z/4))$$, upsampled to full size. This keeps each value between $$0.02$$ and $$0.98$$, so no operator is ever completely switched off and every operator keeps receiving gradients. $$T_i(x)$$ is detached, so no gradient flows from a gate back into its operator, and all gates start at $$0.2$$. The enhanced image $$y$$ is a blend of the operators, weighted per pixel:

$$y = x + \sum_i \hat{g}_i \odot \left(T_i(x) - x\right), \qquad \hat{g}_i = \frac{g_i}{\max\left(1, \sum_j g_j\right)}$$

The output is clipped to $$[0, 1]$$ and passed to the frozen YOLOv8n. The normalization only shrinks the gates at pixels where they add up to more than $$1$$. The code for this blend is in [`spagate.py`](https://github.com/KGalapon/SpaGate-Computer-Vision-Final-Project/blob/main/model/spagate.py):

```python
G = torch.cat(gate_list, dim=1)  # one gate per filter, shape (B, n_filters, H, W)
G_sum = torch.clamp(G.sum(dim=1, keepdim=True), min=1.0)
Gn = G / G_sum  # shrink the gates only where they add up to more than 1

out = x
for i in range(len(outs)):
    out = out + Gn[:, i:i + 1] * (outs[i] - x)  # add each filter's change, weighted per pixel
return out.clamp(0, 1), G
```

The detection loss of the frozen YOLOv8n trains all the blue blocks, and the gates use a learning rate ten times lower than the rest. The encoder has 34,944 parameters, the five parameter-maker heads 77,206, the AOD network 10,971, and the six gates $$6 \times 12{,}337 = 74{,}022$$, which sum to **197,143**. GDIP's released module has 135,315,030 trainable parameters, so SpaGate has about 686 times fewer.

## Datasets and Experimental Setup

### PASCAL VOC (Synthetic Fog)

The **VOC** set follows IA-YOLO: [PASCAL VOC](https://host.robots.ox.ac.uk/pascal/VOC/) images with synthetic fog at ten levels ($$\beta = 0.05$$ to $$0.14$$), letterboxed to $$416 \times 416$$. Training uses **8,111** images, each rendered foggy at a random level with probability $$2/3$$. Testing uses **2,734** clean images (VOC clean) and the same 2,734 images with one fog level each (VOC foggy). All models detect the same five classes: person, car, bus, bicycle, and motorcycle.

### RTTS (Real Haze)

**RTTS** has **4,322** real hazy images and is used for testing only. Neither model sees RTTS during training, which makes it a direct check on whether the enhancement transfers to real haze.

### XWOD (Extreme Weather)

**XWOD** ([Chen et al., 2026](https://arxiv.org/abs/2605.11521)) contains real traffic images in seven extreme-weather types: dust, flooding, fog, heavy rain, snow, tornado, and wildfire. We removed the truck class, which leaves **7,253** training and **2,198** test images. We also used a **Combined** training set, which is the VOC training set plus the XWOD training images. In the results below, XWOD pooled means one mAP50 computed over all 2,198 XWOD test images together, not the mean of the seven weather types.

### Experiments and Training Protocol

SpaGate and GDIP are each trained on VOC and on Combined, which gives four experiments:

| Experiment | Model        | Training set         |
| ---------- | ------------ | -------------------- |
| Exp. 1     | SpaGate-YOLO | VOC                  |
| Exp. 2     | GDIP-YOLO    | VOC                  |
| Exp. 3     | SpaGate-YOLO | Combined (VOC + XWOD) |
| Exp. 4     | GDIP-YOLO    | Combined (VOC + XWOD) |

In all runs, only the enhancement module is trained. [YOLOv8n](https://github.com/ultralytics/ultralytics) is frozen, with its COCO classification rows copied to the five classes, and the loss is its own detection loss. The training setup is shared: **Adam** with a learning rate of $$3 \times 10^{-4}$$ and cosine decay to $$10^{-6}$$, gradient clipping at $$1.0$$, batch size 32, 30 epochs, and seed 42. Augmentation is also identical: rendered depth-dependent fog, blur, noise, JPEG artifacts, random crops, affine transforms, flips, color jitter, wider fog colors, and oversampling of rare classes (bus, motorcycle, bicycle).

For the GDIP baseline, we used the authors' released block: a randomly initialized VGG16 encoder with a 256-dimensional output, seven operators (white balance, gamma, identity, sharpening, defogging, contrast, and tone), and one scalar gate per operator. To make the comparison fair, we changed three things in our GDIP re-implementation: it uses our frozen YOLOv8n instead of a jointly trained YOLOv3, its min-max normalization is done per image instead of per batch, and it is trained using the shared setup above. The GDIP paper describes a five-layer encoder, but the released code uses VGG16, so our parameter count refers to the released code.

For evaluation, we report **mAP50**. For each class, AP50 is the area under the precision-recall curve over multiple confidence thresholds, where a detection counts as correct when its box overlaps a ground-truth box with an IoU of at least $$0.5$$. The mAP50 is the mean of AP50 across classes. Detections below a confidence of $$0.001$$ are discarded, non-maximum suppression uses an IoU of $$0.6$$, and at most 100 detections are kept per image.

## Results

### Main Results

mAP50 by training set, with the trainable parameters of the enhancement module. The best per training set is in bold.

| Train    | Model        | VOC foggy  | VOC clean  | RTTS       | XWOD pooled | Trainable params |
| -------- | ------------ | ---------- | ---------- | ---------- | ----------- | ---------------- |
| -        | YOLOv8n only | 0.7277     | 0.8783     | 0.5479     | 0.4435      | 0                |
| VOC      | GDIP         | 0.8424     | 0.8752     | 0.5685     | -           | 135.3M           |
| VOC      | SpaGate      | **0.8443** | **0.8761** | **0.5695** | -           | 197k             |
| Combined | GDIP         | 0.8386     | 0.8770     | 0.5672     | 0.4483      | 135.3M           |
| Combined | SpaGate      | **0.8413** | **0.8804** | **0.5884** | **0.4658**  | 197k             |

Both modules recover most of the performance lost to fog without hurting clean images. On foggy VOC, they raise YOLOv8n's mAP50 by about $$0.11$$ to $$0.12$$. On clean images, no module is more than $$0.0031$$ below YOLOv8n, and SpaGate trained on Combined is $$0.0021$$ above it. Thus, the modules learn to leave clear images close to unchanged.

Trained on VOC, SpaGate matches GDIP with about 686 times fewer parameters. The differences on foggy VOC ($$+0.0019$$) and RTTS ($$+0.0010$$) are about the size of the noise we see when rerunning the same configuration (around $$\pm 0.0015$$), so we treat Exp. 1 and 2 as comparable. SpaGate still reaches this with only 197,143 trainable parameters instead of 135,315,030.

Trained on Combined, SpaGate outperforms GDIP on real bad-weather data. On RTTS, which neither model saw in training, SpaGate reaches $$0.5884$$ against $$0.5672$$ for GDIP. Adding XWOD raised SpaGate's RTTS score by $$0.0189$$ (from $$0.5695$$), while it changed GDIP's by $$-0.0013$$. On XWOD pooled, SpaGate reaches $$0.4658$$ against $$0.4483$$ for GDIP and $$0.4435$$ for YOLOv8n.

### Training Loss

![Training loss per epoch for GDIP-YOLO and SpaGate-YOLO](/assets/Media/SpaGate_YOLO/train_curves.png)

Above is the training loss per epoch, which is the detection loss of the frozen YOLOv8n. The left panel is for the VOC-trained models (Exp. 1 and 2), and the right panel is for the Combined-trained models (Exp. 3 and 4). It is important to note that the two panels should not be compared with each other, since their training sets are different. Each line is a single run (seed 42).

In both panels, SpaGate's loss falls over the 30 epochs, from about $$3.20$$ to $$3.08$$ on VOC and from about $$3.72$$ to $$3.62$$ on Combined, although it is noisy from epoch to epoch. GDIP's loss, on the other hand, stays close to its starting value. One likely reason is that GDIP's encoder has 135.3M randomly initialized parameters, and the shared settings (learning rate $$3 \times 10^{-4}$$, 30 epochs) may not suit an encoder of that size. We did not test this.

### Training Time and Memory

SpaGate is also cheaper to train than GDIP. On both training sets, SpaGate takes about **2.1 to 2.2 times** less time per epoch (**52.5 seconds** against **113.3 seconds** on VOC, and **101.2 seconds** against **214.6 seconds** on Combined), and its peak GPU memory is about **38%** lower (**8.89 GiB** against **14.25 GiB** on VOC, and **8.93 GiB** against **14.30 GiB** on Combined). All runs used a single NVIDIA A100 GPU on [Modal](https://modal.com). The table below comes from the training logs of each run (peak memory is the largest memory allocated on the GPU during an epoch, and the time is the mean over the 30 epochs):

| Training set | Module  | Time per epoch (s) | Total for 30 epochs (min) | Peak GPU memory (GiB) |
| ------------ | ------- | ------------------ | ------------------------- | --------------------- |
| VOC          | GDIP    | 113.3              | 56.6                      | 14.25                 |
| VOC          | SpaGate | **52.5**           | **26.2**                  | **8.89**              |
| Combined     | GDIP    | 214.6              | 107.3                     | 14.30                 |
| Combined     | SpaGate | **101.2**          | **50.6**                  | **8.93**              |

However, the saving in memory is much smaller than the saving in parameters (about 686 times). One likely reason is that both pipelines must keep the activations of the frozen YOLOv8n for a batch of 32 images, so that the detection loss can reach the enhancement module, and these activations do not depend on the size of the module. We did not test this. The numbers also come from a single run of each configuration, so they should be read as approximate. Thus, SpaGate is cheaper to train than GDIP, though not by anything close to its parameter ratio.

### Results per Class and per Weather Type

Table 2 shows the AP50 per class on RTTS. The gain of SpaGate trained on Combined comes from the rarer classes. Against YOLOv8n, it gains $$0.0968$$ AP50 on motorcycles, $$0.0607$$ on bicycles, and $$0.0275$$ on buses, while the person class is essentially unchanged.

| Model (train)      | person     | car        | bus        | bicycle    | motorcycle |
| ------------------ | ---------- | ---------- | ---------- | ---------- | ---------- |
| YOLOv8n only       | 0.8010     | 0.6707     | 0.3929     | 0.4588     | 0.4161     |
| GDIP (VOC)         | 0.8026     | 0.6796     | 0.4051     | 0.4910     | 0.4642     |
| SpaGate (VOC)      | 0.8009     | **0.6882** | 0.3977     | 0.4709     | 0.4896     |
| GDIP (Combined)    | **0.8037** | 0.6711     | 0.3938     | 0.4979     | 0.4696     |
| SpaGate (Combined) | 0.8027     | 0.6867     | **0.4204** | **0.5195** | **0.5129** |

Table 3 shows the mAP50 for each XWOD weather type, for the Combined-trained models, with the number of test images in parentheses.

|           | dust (145) | flooding (988) | fog (102)  | heavy rain (224) | snow (314) | tornado (142) | wildfire (283) |
| --------- | ---------- | -------------- | ---------- | ---------------- | ---------- | ------------- | -------------- |
| YOLOv8n   | 0.407      | 0.526          | 0.517      | 0.102            | **0.722**  | **0.562**     | 0.439          |
| GDIP      | 0.421      | 0.527          | **0.539**  | 0.120            | 0.716      | 0.561         | 0.432          |
| SpaGate   | **0.472**  | **0.558**      | 0.537      | **0.132**        | 0.702      | 0.550         | **0.454**      |

The gain is not uniform across weather types. SpaGate is best on dust, flooding, heavy rain, and wildfire, and level with GDIP on fog. On snow and tornado, however, both modules fall below YOLOv8n, by $$0.019$$ and $$0.012$$ for SpaGate. This may be because snow and tornado scenes are already bright and high in contrast, so an enhancement learned mostly from fog may remove fine detail and hurt detection. With only 314 and 142 test images for these two types, the drops may also be due to noise.

### Example Detections

![Detections of YOLOv8n, GDIP-YOLO, and SpaGate-YOLO on four example images](/assets/Media/SpaGate_YOLO/detections.png)

Above are the detections (confidence of at least $$0.25$$) of YOLOv8n, GDIP-YOLO, and SpaGate-YOLO, with the Combined-trained models, on one image each from foggy VOC, RTTS, XWOD fog, and XWOD flooding. The GDIP and SpaGate columns show their enhanced images. In the RTTS image, all three detectors find the near car, but SpaGate's confidence is $$0.70$$ against $$0.41$$ and $$0.40$$. In the XWOD fog image, the faint cars on the left receive higher confidence after SpaGate. These are single examples, not test-set averages, but they agree with the scores above.

## Interpretability: What the Gates Show

![Gate maps of SpaGate-YOLO for four example images](/assets/Media/SpaGate_YOLO/gate_maps.png)

Above are the gate maps of SpaGate trained on Combined, with one gate map per operator for each image (white is $$1$$, black is $$0$$). "Fourier" is the Gaussian high-pass filter and "convolution" is the learnable kernel filter. The mean gate value is the mean of a gate map over the photo area, excluding the letterbox:

| Image          | Contrast stretch | Convolution | Defog    | Fourier  | Histogram eq. | AOD      |
| -------------- | ---------------- | ----------- | -------- | -------- | ------------- | -------- |
| VOC foggy      | 0.09             | 0.35        | 0.28     | **0.60** | 0.10          | 0.56     |
| RTTS           | 0.40             | 0.29        | 0.32     | **0.70** | 0.07          | **0.70** |
| XWOD fog       | 0.07             | 0.25        | 0.31     | **0.86** | 0.04          | 0.83     |
| XWOD flooding  | 0.55             | 0.36        | **0.78** | 0.22     | 0.17          | 0.47     |

Immediately, we see that the gates change with the image. In fog and haze, the high-pass and AOD gates dominate, with mean gates of $$0.60$$ and $$0.56$$ on foggy VOC, $$0.70$$ and $$0.70$$ on RTTS, and $$0.86$$ and $$0.83$$ on XWOD fog, while the tone curve's gate drops to $$0.07$$ to $$0.09$$ on the synthetic and XWOD fog images. In the flooding image, dark-channel defogging dominates (mean gate of $$0.78$$). Histogram equalization is used the least in all four examples ($$0.04$$ to $$0.17$$). Thus, SpaGate applies different operators to different weather.

The gates also change within an image. The high-pass gate is high over bright, washed-out regions (fog-covered sky and road, light-colored vehicles) and low on dark objects such as dark cars and poles. This is something a single scalar gate per operator cannot do.

Lastly, the learned operator settings also adapt to the input. The figures below show the settings of SpaGate trained on Combined for a foggy VOC image and for the clean version of the same image. Each figure shows the tone curve per color channel (labeled "generalized contrast stretch"), the gain of the Gaussian high-pass filter $$H(f)$$ with its cutoff $$d_0$$ and exponents $$\gamma_L$$ and $$\gamma_H$$, the AOD gain $$K(x)$$ averaged over RGB with its offset $$b$$, the haze removal strength $$\omega$$, and the two $$9 \times 9$$ learnable kernels per color channel.

![Learned operator settings of SpaGate-YOLO (trained on Combined) for a foggy VOC image](/assets/Media/SpaGate_YOLO/filters_foggy.png)
_Learned operator settings on a foggy VOC image_

![Learned operator settings of SpaGate-YOLO (trained on Combined) for a clean VOC image](/assets/Media/SpaGate_YOLO/filters_clean.png)
_Learned operator settings on the clean version of the same image_

The two sets of settings differ clearly. On the foggy image, the tone curve bends well below the identity line, the high-pass filter boosts almost all frequencies (up to $$2.50$$ times, with $$d_0 = 0.011$$), and the kernel weights are visibly larger. On the clean image, the tone curve stays close to the identity line, the high-pass filter lowers the slowest frequencies ($$\gamma_L = 0.78$$) and boosts only the faster ones ($$d_0 = 0.121$$, $$\gamma_H = 2.24$$), and the kernel weights are smaller. The haze removal strength $$\omega$$ shows the same pattern: it is $$0.93$$ on the foggy VOC image, $$0.79$$ on the RTTS image, and $$0.13$$ on the clean VOC image. Moreover, the tone curves and kernels for the synthetic-fog image and the real RTTS image are nearly identical in shape, which suggests that SpaGate learns consistent enhancement parameters for fog across datasets. These are single examples and not test-set averages, but the other fog-like examples we checked (heavy rain, wildfire smoke) follow the same pattern.

## Limitations

This is a tentative version of the project, given the limited time in the semester, and several of the limitations below follow from that. First, we have not yet evaluated on Philippine traffic images, which motivate this work, due to a lack of available data. Second, each configuration was trained once (seed 42), and the VOC-trained differences are within evaluation noise. Third, the fog in the VOC set is synthetic, and the XWOD weather types have small test splits (e.g., 102 fog images and 142 tornado images), so the per-weather numbers are noisy.

Fourth, the shared training setup was not tuned for either module, and it may be less suitable for GDIP's large encoder than for SpaGate. Finally, our GDIP differs from the original in the YOLO version, the input normalization, and the training settings, so its scores are not comparable with those in the GDIP paper.

## Points for Improvement and Future Direction

Of course, this is a tentative version of the project, given the limited time in the semester. We intend to improve the training setup for GDIP, by tuning the hyperparameters of GDIP and SpaGate separately before comparing them, because a shared setup may favor one of them. We also plan to run multiple seeds for every experiment, so that differences like the VOC-trained ones can be separated from noise. A further step is to evaluate on Philippine road scenes, since they are the reason for the project.

Nevertheless, we are quite proud of this project. It answered the original questions we had, and we certainly grew along the way. Some important learnings were:

- designing a **per-pixel gating** module that blends **classical image operators** and is trained only through the loss of a **frozen detector**
- implementing **dark-channel defogging**, **Gaussian high-pass filtering**, **histogram equalization**, and an **AOD-style dehazing filter** as differentiable operations in **PyTorch**
- building a controlled comparison with **GDIP** (same frozen detector, loss, recipe, and augmentation) and evaluating it with **mAP50** on synthetic and real bad-weather data
- reading **gate maps** to see which operators act on which image regions

It also reinforced our skills in **PyTorch** and **experimental design**.

Thank you for reading!
