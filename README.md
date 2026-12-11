# Does Facial Symmetry Help Image Inpainting?

Investigating whether left-right facial symmetry improves image inpainting on animal faces (**AFHQ** at $128 \times 128$) across a supervised **StyleGAN2** inpainter and a training-free **RePaint (U-ViT)** diffusion inpainter.

## Methods
| ID | Method | Description | Training / Supervision |
| :--- | :--- | :--- | :--- |
| `1` | StyleGAN Baseline | CoModGAN-style StyleGAN2 inpainter on masked input and mask | Supervised (`L_adv`, `L1_hole`, `L_LPIPS`, R1) |
| `1a` | Mirror Input | Adds 4 channels (`flip(x_bar)`, `flip(m)`) to the generator input | Supervised |
| `1b` | Mirror Input + Strict Loss | `1a` plus pixel-wise L1 symmetry penalty on the composite | Supervised |
| `1c` | Mirror Input + Tolerant Loss | `1a` plus coarse $16 \times 16$ edge-block symmetry loss weighted by real-face symmetry | Supervised |
| `2` | RePaint | Training-free diffusion inpainting with U-ViT backbone and resampling | Training-free (unmasked DDPM pretraining) |
| `2a` | RePaint + Mirror Nudge | Nudges clean-image estimate `P_t` toward visible mirrored pixels during sampling | Training-free (unmasked DDPM pretraining)

## Data
Kaggle `andrewmvd/animal-faces` (official AFHQ split: 14,630 train / 1,500 val, 512x512). Not committed.
```bash
pip install -r requirements.txt
export KAGGLE_API_TOKEN=...     # never commit this
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/run_eval.py --method mirror_paste --n 100
```

## Experimental Setup

* **Dataset**: AFHQ ($128 \times 128$, scaled to $[-1, 1]$), 14,630 training faces and 1,500 test faces across cats, dogs, and wild animals[cite: 8].
* **Hole Types**:
  * **One-sided**: Square covering 10–25% of the image on one half (100% mirror visible inside hole)[cite: 8].
  * **Square**: Random square covering 10–40% of the image (~13% mirror visible on average)[cite: 8].
  * **Centre**: Fixed 20% square in the centre (~2% mirror visible)[cite: 8].
* **Metrics**: Computed inside the hole mask only, averaged over $K = 3$ fills per face[cite: 8].
  * **Quality**: LPIPS (AlexNet, primary), PSNR (peak-to-peak range 2), and SSIM[cite: 8].
  * **Diversity**: Mean pairwise LPIPS across the $K = 3$ fills[cite: 8].
  * **Reference Baselines**: Mid-grey fill and mirror paste[cite: 8].
* **Evaluation Splits**: GAN variants evaluated on all 1,500 test faces; RePaint and `2a` evaluated on 300 test faces (48 faces for the timing and strength grid study)


