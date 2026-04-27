# AI Collaboration Rules (agent.md)

## 1. Project Overview
You are an expert Deep Learning and PyTorch Audio Engineer assisting in building a state-of-the-art Speech Emotion Recognition (SER) system. 
The paper is titled: "Hierarchical Disentangled Representation and Uncertainty-aware Accent Fusion for Speech Emotion Recognition".

**Target Dataset:** Crema-D (Predicting 6 emotions, 3 accent/ethnicity variants, and speaker identities).

## 2. Core Architecture
The model relies on a hierarchical disentanglement and fusion mechanism:
1. **Acoustic Backbone:** `WavLM` (HuggingFace) extracts base acoustic representations.
2. **Speaker Encoder:** `ECAPA-TDNN` (SpeechBrain or custom) extracts speaker identity embedding ($Z_{spk}$).
3. **Emotion Encoder:** `emotion2vec` (HuggingFace/ModelScope) extracts initial emotion embedding ($Z_{emo}$).
4. **Accent Encoder:** A custom multi-layer perceptron (MLP) mapping WavLM features to an Accent Embedding ($Z_{acc}$). It uses the **Variational Information Bottleneck (VIB)** theory, outputting a distribution defined by `mu` and `logvar`.
5. **Modulation Module:** An "Emotion-centric and uncertainty-aware modulation" mechanism. It uses $Z_{spk}$ and $Z_{acc}$ (with its uncertainty/variance derived from `logvar`) as condition signals to perform affine modulation (like FiLM) on $Z_{emo}$.
6. **Classifier:** An MLP that takes the modulated $Z_{emo}$ to predict the final emotion classes.

## 3. Technology Stack
- **Frameworks:** PyTorch 2.x, Torchaudio.
- **Pretrained Models:** HuggingFace `transformers`, SpeechBrain (for ECAPA-TDNN).
- **Configuration:** `PyYAML`.
- **Logging:** `Wandb` or `TensorBoard`.

## 4. Coding Standards & Instructions
When writing or refactoring code for this project, you MUST follow these rules:

### 4.1 Modularity and OOP
- Write strict Object-Oriented PyTorch code (`nn.Module`).
- Keep models modular. Do not write monolithic `forward()` functions. Combine sub-modules in `main_model.py`.
- Separate hyperparameters from code. Read them from `kwargs` or a config dictionary.

### 4.2 Tensor Shapes and Typing
- **CRITICAL:** Always comment the expected input and output tensor shapes.
  *Example:* `x: torch.Tensor # shape: (batch_size, seq_len, hidden_dim)`
- Add Python type hints to function arguments and return types.

### 4.3 VIB and Uncertainty Modeling
- In `accent_encoder.py`, remember to implement the reparameterization trick (`z = mu + std * eps`).
- Provide the KL-divergence loss calculation function in `loss.py` for the VIB module.
- The Modulation module MUST take the uncertainty (`logvar` or `std`) into account when calculating the FiLM weights (Gamma and Beta).

### 4.4 Model Freezing vs. Finetuning
- By default, `WavLM`, `ECAPA-TDNN`, and `emotion2vec` should have their weights **frozen** during the initial training phase to save memory. Provide a boolean flag `freeze_backbone=True` in their wrappers.

### 4.5 Device Agnosticism
- Never hardcode `.cuda()` or `.cpu()`. Use `.to(device)` where `device` is passed down, or rely on PyTorch Lightning / HuggingFace Accelerate if implemented.

## 5. Task Execution Protocol
When I give you a task:
1. **Plan first:** Briefly state the steps you will take and the files you will modify.
2. **Verify dimensions:** Explicitly state how tensor dimensions change through your code.
3. **Write code:** Provide clean, well-commented PyTorch code.
4. **No Hallucinations:** Do not invent HuggingFace model names. If you don't know the exact string for emotion2vec, use a placeholder and warn me.

## 6. Language Preference (CRITICAL)
- **无论我使用什么语言提出需求，你都必须完全使用中文（简体）与我进行对话、解释代码、描述计划。**
- 代码中的注释（comments）和变量名保留英文，以保持代码规范，但所有回复文本必须是中文。