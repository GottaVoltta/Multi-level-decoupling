# 第二章损失函数对齐说明

本文档对应实现文件：`utils/loss.py`。  
记：

- `X` 为 `WavLM` 的 pooled 特征，维度为 `768`
- `Z_spk`、`Z_emo`、`Z_acc` 分别为说话人、情感、口音表征
- `B` 为 batch 大小

## 1. 变分信息瓶颈损失 `L_VIB`

口音编码器遵循论文中的 VIB 目标：

\[
\mathcal{L}_{VIB}
=
\mathbb{E}_{x}
\left[
-\log q(y_{acc}\mid z_{acc})
+ \beta \cdot \mathrm{KL}(p(z_{acc}\mid x), p_0(z))
\right]
\]

实现中拆成两部分：

- `accent_ce`：口音分类交叉熵
- `kl`：`q(z|x)` 与标准高斯先验之间的 KL 散度

最终：

\[
\mathcal{L}_{VIB}
=
\mathcal{L}_{CE}^{acc}
+ \beta \mathcal{L}_{KL}
\]

## 2. 任务损失 `L_task`

根据论文，任务损失用于监督说话人分支和情感分支：

\[
\mathcal{L}_{task}
=
-\frac{1}{B}
\sum_{i=1}^{B}
\mathbf{y}_i \cdot \log \hat{\mathbf{y}}_i
\]

代码里对应三项交叉熵：

- `speaker_task`：`Z_spk -> speaker_logits`
- `emotion_task`：`Z_emo -> emotion_aux_logits`
- `emotion_fusion`：融合后的 `\tilde{Z}_{emo} -> emotion_logits`

其中最终情感分类同样复用交叉熵形式。

## 3. 对抗损失 `L_adv`

论文中的对抗判别器基于梯度反转层，对口音表征中的非口音信息进行分类：

\[
\mathbf{Z}_{adv} = \mathrm{GRL}_{\lambda_{grl}}(\mathbf{Z}_{acc})
\]

\[
\mathcal{L}_{adv}
=
\frac{1}{B}\sum_{i=1}^{B}
\mathcal{L}_{CE}(\hat{\mathbf{y}}_i, \mathbf{y}_i)
\]

实现中分为：

- `adv_spk`：用 `speaker_labels` 监督 `adv_spk_logits`
- `adv_emo`：用 `emotion_labels` 监督 `adv_emo_logits`

然后按权重合成：

\[
\mathcal{L}_{adv}^{all}
=
\lambda_{adv}^{spk}\mathcal{L}_{adv}^{spk}
+ \lambda_{adv}^{emo}\mathcal{L}_{adv}^{emo}
\]

## 4. 独立性损失 `L_indep`

论文通过交叉相关矩阵约束 `Z_acc` 与 `Z_spk / Z_emo` 的低相关性：

\[
\mathbf{C}
=
\frac{\tilde{\mathbf{Z}}_{acc}^{\top}\tilde{\mathbf{Z}}}{B-1}
\]

\[
\mathcal{L}_{corr}(\mathbf{Z}_{acc}, \mathbf{Z})
=
\frac{1}{d_{acc}d}
\sum_{u=1}^{d_{acc}}
\sum_{v=1}^{d}
C_{uv}^{2}
\]

\[
\mathcal{L}_{indep}
=
\lambda_{spk}^{indep}\mathcal{L}_{corr}(Z_{acc}, Z_{spk})
+ \lambda_{emo}^{indep}\mathcal{L}_{corr}(Z_{acc}, Z_{emo})
\]

## 5. 重构损失 `L_recon`

为避免口音表征过度压缩，论文使用均方误差约束原始特征与重构特征：

\[
\mathcal{L}_{recon}
=
\frac{1}{B}
\sum_{i=1}^{B}
\|x_i - \hat{x}_i\|_2^2
\]

实现中重构目标是 `WavLM` 的 pooled 特征 `X`。

## 6. 口音表征总损失 `L_acc_total`

与论文公式一致，代码中的口音总损失为：

\[
\mathcal{L}_{acc}^{total}
=
\mathcal{L}_{VIB}
+ \lambda_{adv}\mathcal{L}_{adv}^{all}
+ \lambda_{indep}\mathcal{L}_{indep}
+ \lambda_{recon}\mathcal{L}_{recon}
\]

## 7. 最终训练总损失

在口音分支总损失之外，再叠加说话人任务、情感辅助任务和最终情感分类任务：

\[
\mathcal{L}_{total}
=
\lambda_{acc}\mathcal{L}_{acc}^{total}
+ \lambda_{spk}\mathcal{L}_{speaker}
+ \lambda_{emo}\mathcal{L}_{emotion\_aux}
+ \lambda_{fusion}\mathcal{L}_{emotion\_fusion}
\]

这样既保持了第二章中口音解耦部分的公式结构，也让融合后的情感分类器能够被直接监督训练。
