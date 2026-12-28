# Motion generation experiments

These offline experiments use the project's baked Unity `MotionClip` assets. They do not control a character or establish physical realism. The source clips' usage rights and permission for any distribution or derivative use still need to be checked.

- `motion_vae.py`: variational autoencoder with reparameterization and a KL term. Model selection uses the validation clip only; test reconstructions and sampled windows are stored separately.
- `motion_gan.py`: small adversarial generator/discriminator. The final checkpoint is retained; discriminator scores and distances are diagnostics, not quality certification.
- `motion_diffusion.py`: DDPM epsilon prediction and ancestral sampling.

Each configuration uses the same source-clip-disjoint split: Idle/Walk/Jog for training, Stop for validation, Pass/Shot for test. Only 97 training windows, 6 validation windows, and 20 overlapping test windows are available at the configured window size and stride. Windows from the same clip are correlated and are not independent examples. Normalization is fitted only on training windows. Duplicate source names/content are rejected. Positions use the first frame's hip as the horizontal origin, rotations are unit quaternions with temporal sign continuity. No retargeting or Unity import is performed.

From the repository root, with the project environment already installed:

```powershell
.venv\Scripts\python.exe -m unittest discover -s training\generative\tests
.venv\Scripts\python.exe -m training.generative.motion_vae --out experiments\generative\vae_new --seed 1
.venv\Scripts\python.exe -m training.generative.motion_gan --out experiments\generative\gan_new --seed 1
.venv\Scripts\python.exe -m training.generative.motion_diffusion --out experiments\generative\diffusion_new --seed 1
```

Every output directory must be new. Each run records its configuration and/or checkpoint, seed, source hashes, held-out split, and metrics. Generated `.npz` arrays are short independent pose windows (`[sample, window, 14 segments, 7 position/quaternion values]`), not continuous animation clips. The three models' output arrays and seeds should be evaluated with the same procedure before comparing them.

The saved VAE runs `vae_seed5`–`vae_seed7` yield mean held-out segment-position error around 0.16–0.17 m versus 0.22 m for the train mean pose, and mean quaternion error around 34–36 degrees; this is not enough evidence of useful generated football motion. GAN diversity diagnostics are substantially below the training-window reference in the first run and may indicate mode collapse. No physics, contact, joint-limit, perceptual quality or memorization claim is established. More licensed clips, subject/source-level holdouts, reliable pose/contact metrics, multiple seeds, and Unity evaluation are necessary before use in a player policy.

The first diffusion sampling runs produced severe numeric drift (mean segment-connection deviation ~3.3 m). An experimental clipped-denoising variant bounds the predicted clean vector but still shows ~0.28 m average segment-connection deviation and roughly 15–20% of foot positions below ground. It is **not acceptable for character use**. The clip is a numerical bound, not a physics constraint. Both the unclipped and clipped experiments inspected the held-out clips, so these comparisons are exploratory; a new untouched test set is needed for a final claim. `evaluate_motion.py` can compare saved generated windows and writes diagnostics, including approximate bone-length and foot-height proxies. Its low-foot movement statistic is not a contact detector. See `experiments/generative/motion_comparison.json` and `diffusion_clipped_comparison.json`.

The initial data split had 78 idle windows, 7 walk windows and 12 jog windows. Current configurations give each training clip equal sampling probability and fit normalization with equal clip weight; this oversamples short clips and does not create new independent examples. The `*_balanced_seed1`–`*_balanced_seed3` exploratory runs and `balanced_three_seed_comparison.json` record three runs per model: VAE diversity increased somewhat, but GAN diversity and diffusion skeleton proxies remained poor. The model families are not approved for Unity playback. Earlier `vae_seed5`–`vae_seed7`, `gan_seed1`–`gan_seed3` and `diffusion_seed1`–`diffusion_seed3` were trained before this balancing change; their metrics remain historical. Clip balancing and denoising choices were informed by exploratory comparisons, so a new independent test set is still required.


