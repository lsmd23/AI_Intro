# 训练超参数

- train 1:

```bash
python -m unified_model.train --model vae --batch_size 256 --n_epochs 100 --output_dir out/vae_1 --latent_size 150 --hidden_size 256 --beta 1.0
```

FID Score:

```plaintext
FID score for 10 classes: [139.21991  91.98372 116.36609  84.81189 174.75241 153.97281 107.88485
 129.59824 136.8825  157.36859]
```

- train 2:

```bash
python -m unified_model.train --model vae --batch_size 512 --n_epochs 400 --output_dir out/vae_2 --latent_size 300 --hidden_size 512 --beta 1.0
```

FID Score:

```plaintext
FID score for 10 classes: [104.62641   43.15502   72.91892   59.219246 116.18802   83.86355
  92.45088   86.38453  107.66388  121.325035]
```

- train 3:

```bash
python -m unified_model.train --model vae --batch_size 512 --n_epochs 300 --output_dir out/vae_3 --latent_size 300 --hidden_size 512 --beta 1.0
```

FID Score:

```plaintext
[493.23813 238.24849 350.74295 238.50163 463.1574  344.6912  341.3989
 302.24655 297.3276  282.756  ]
```

- train 4:

```json
"args": [
                "--model",
                "vae",
                "--batch_size",
                "128",
                "--n_epochs",
                "50",
                "--output_dir",
                "out/vae_4", // 输出目录的名称
                "--latent_size",
                "100",
                "--hidden_size",
                "256",
                "--beta",
                "1.0"
            ]
```

FID Score:

```plaintext
xxx
```

- train5:

```json
"args": [
                "--model",
                "vae",
                "--batch_size",
                "1024",
                "--n_epochs",
                "100",
                "--output_dir",
                "out/vae_5", // 输出目录的名称
                "--latent_size",
                "200",
                "--hidden_size",
                "512",
                "--beta",
                "1.0"
            ]
```

score:

```plaintext
FID score for 10 classes: [ 64.178764  87.32223  135.35425   96.964096 198.3716   139.6801
  97.982834  88.096825  86.852     62.947826]
```

- train6:

```json
"args": [
                "--model",
                "vae",
                "--batch_size",
                "2048",
                "--n_epochs",
                "400",
                "--output_dir",
                "out/vae_6", // 输出目录的名称
                "--latent_size",
                "400",
                "--hidden_size",
                "1024",
                "--beta",
                "1.0"
            ]
```

score:

```txt
FID score for 10 classes: [ 21.433367   10.4339285  61.369724   50.329147  120.88598    49.320187
  74.33877    71.91089    65.715126   51.632355 ]
```

- train 7:

```json
            "args": [
                "--model",
                "vae",
                "--batch_size",
                "2048",
                "--n_epochs",
                "100",
                "--output_dir",
                "out/vae_7", // 输出目录的名称
                "--latent_size",
                "500",
                "--hidden_size",
                "1024",
                "--beta",
                "1.0"
            ]
```
换用均方误差损失
score:

```txt
FID score for 10 classes: [ 8.315542   7.1433973 59.657516  20.212679  76.24195   32.817047
 27.359678  32.558796  24.005016  14.695817 ]
```

```json
"args": [
                "--model",
                "vae",
                "--batch_size",
                "1024",
                "--n_epochs",
                "50",
                "--output_dir",
                "out/vae_13", // 输出目录的名称
                "--latent_size",
                "500",
                "--hidden_size",
                "1024",
                "--beta",
                "1.0"
            ]

FID score for 10 classes: [ 9.739443   4.8243265 43.39673   21.423534  67.96537   39.2306
 23.583618  33.22081   42.412148  14.741911 ]
```

"args": [
                "--model",
                "vae",
                "--batch_size",
                "1024",
                "--n_epochs",
                "50",
                "--output_dir",
                "out/vae_14", // 输出目录的名称
                "--latent_size",
                "350",
                "--hidden_size",
                "1024",
                "--beta",
                "1.0"
            ]
FID score for 10 classes: [12.9848585  6.6148357 39.380398  27.925238  74.82577   33.243073
 22.354723  37.507034  24.77754   12.91822  ]


 [18.02151   9.953996 37.866783 31.090265 28.757532 84.603325 31.818178        
 44.01823  42.23981  18.471848]