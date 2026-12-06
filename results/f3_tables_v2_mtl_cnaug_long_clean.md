# F3 and TGS-adaptation tables, set v2_mtl_cnaug_long_clean
## e21 zero-shot transfer (Table f3)
mAP 0.809 / 0.332; IoU salt tiles 0.748 / 0.012; predicted / true share 0.230 / 0.243 and 0.005 / 0.130; ECE 1.26 (1.26) / 8.94 (8.94); temperature fitted: False
gate flag rate F3 0.00--0.01, TGS 0.09--0.11; shift-detection AUROC 0.31--0.59
referral AURC entropy 0.354 (random 0.678), MI 0.368; mAP at 50% coverage 0.60 / 0.59
TGS RCPS threshold 0.107: missed salt F3 all 0.500, test volumes 0.572; pixel-error AUROC {'f3': 0.7881188844290823, 'tgs_test': 0.914942598532299}
## e34 adaptation table (f3_blocked_10draws); rows as in Table adapt
% protocol P, K = 80: calibration salt tiles 25--30, held-out salt 48--56, trivial RCPS threshold (0) in 0 of 10 draws
% protocol P, K = 100: calibration salt tiles 31--38, held-out salt 34--43, trivial RCPS threshold (0) in 0 of 10 draws
TGS ensemble, TGS threshold (all test-volume tiles) & 0.107 & 0.549 & -- & 0.34 & 0.85 & 0.137 & -- \\
TGS ensemble, TGS threshold (held-out, K = 100) & 0.107 & 0.503--0.614 & -- & 0.27--0.40 & 0.6--1.1 & 0.093--0.191 & -- \\
%   median missed 0.529, draws above alpha 10 of 10, median precision 0.35, n = 10
$K = 100$, no fine-tuning, RCPS & 0.000--0.004 & 0.000--0.069 & 0\%--2\% & 0.10--0.22 & 3.5--7.1 & 0.000--0.004 & -- \\
%   median missed 0.007, draws above alpha 0 of 10, median precision 0.15, n = 10
$K = 100$, fine-tuned, threshold 0.5 & 0.500 & 0.137--0.429 & -- & 0.78--0.92 & 0.7--1.1 & 0.440--0.612 & 0.781--0.792 \\
%   median missed 0.312, draws above alpha 10 of 10, median precision 0.84, n = 10
$K = 80$, fine-tuned, RCPS & 0.007--0.098 & 0.000--0.051 & 0\% & 0.26--0.50 & 1.8--3.5 & 0.012--0.289 & 0.783--0.797 \\
%   median missed 0.010, draws above alpha 0 of 10, median precision 0.35, n = 10
$K = 100$, fine-tuned, RCPS & 0.015--0.156 & 0.000--0.046 & 0\%--2\% & 0.34--0.61 & 1.5--2.8 & 0.041--0.447 & 0.781--0.792 \\
%   median missed 0.007, draws above alpha 0 of 10, median precision 0.42, n = 10
$K = 100$, fine-tuned, CRC & 0.127--0.316 & 0.025--0.134 & 21\%--36\% & 0.54--0.71 & 1.2--1.8 & 0.380--0.539 & 0.781--0.792 \\
%   median missed 0.066, draws above alpha 1 of 10, median precision 0.65, n = 10
% K = 80 resplit mean missed: RCPS 0.006--0.015, CRC 0.069--0.082; RCPS resplit precision 0.28--0.44
% K = 100 resplit mean missed: RCPS 0.013--0.026, CRC 0.074--0.088; RCPS resplit precision 0.38--0.49
% K = 80 monitor after adaptation (calibration-half reference): F3 false alarms n=25 0.000--0.902, TGS detection n=50 0.27--1.00
% K = 100 monitor after adaptation (calibration-half reference): F3 false alarms n=25 0.000--0.256, TGS detection n=50 0.09--1.00
% protocol T (training-volume labels), K = 100:
Training volume, $K = 100$, fine-tuned, RCPS & 0.008--0.249 & 0.003--0.118 & 0\%--87\% & 0.20--0.47 & 1.7--4.0 & 0.008--0.366 & 0.780--0.790 \\
%   median missed 0.044, draws above alpha 1 of 10, median precision 0.34, n = 10
Training volume, $K = 100$, fine-tuned, CRC & 0.060--0.401 & 0.022--0.330 & 0\%--100\% & 0.29--0.57 & 1.0--2.8 & 0.074--0.452 & 0.780--0.790 \\
%   median missed 0.182, draws above alpha 7 of 10, median precision 0.46, n = 10
% protocol T (training-volume labels), K = 164:
Training volume, $K = 164$, fine-tuned, RCPS & 0.044--0.223 & 0.033--0.087 & 0\%--26\% & 0.33--0.50 & 1.7--2.4 & 0.035--0.341 & 0.782--0.795 \\
%   median missed 0.059, draws above alpha 0 of 10, median precision 0.39, n = 10
Training volume, $K = 164$, fine-tuned, CRC & 0.172--0.378 & 0.123--0.252 & 80\%--100\% & 0.42--0.57 & 1.2--1.7 & 0.301--0.418 & 0.782--0.795 \\
%   median missed 0.191, draws above alpha 10 of 10, median precision 0.50, n = 10
## e38 depth prior (f3_depth_baseline_10draws), paired with e34 by draw
% P, K = 80: prior RCPS missed 0.000--0.237 (above alpha 1 of 10), precision 0.11--0.27, area 3.3--6.4, trivial threshold in 6 of 10
%   ensemble minus prior precision per draw: -0.01--0.38 (median 0.22)
% P, K = 100: prior RCPS missed 0.000--0.072 (above alpha 0 of 10), precision 0.12--0.22, area 4.2--6.0, trivial threshold in 1 of 10
%   ensemble minus prior precision per draw: 0.12--0.42 (median 0.26)
% T, K = 100: prior RCPS missed 0.000--0.055, precision 0.11--0.21
% T, K = 164: prior RCPS missed 0.028--0.079, precision 0.19--0.21
## e41 section as calibration unit and contiguous hold-out (f3_section_level_10draws)
% calibration salt sections 10--17; section RCPS trivial (lambda 1) in 10 of 10 draws
$K = 100$, fine-tuned, RCPS per section & 0.000 & 0.000 & 0\% & 0.10--0.13 & 5.6--7.1 & 0.000--0.002 & -- \\
$K = 100$, fine-tuned, CRC per section & 0.025--0.164 & 0.001--0.091 & 0\%--10\% & 0.41--0.59 & 1.5--2.3 & 0.064--0.365 & -- \\
$K = 100$, fine-tuned, RCPS per section [section mean] & 0.000 & 0.000 & 0\% & 0.10--0.13 & 5.6--7.1 & 0.000--0.002 & -- \\
$K = 100$, fine-tuned, CRC per section [section mean] & 0.025--0.164 & 0.001--0.120 & 0\%--24\% & 0.41--0.59 & 1.5--2.3 & 0.064--0.365 & -- \\
% resplits section_crc_0.1: mean section-mean missed 0.015--0.064, share of resplits with section mean above alpha 0\%--24\%, mean share of sections above alpha 4\%--15\%
% resplits tile_rcps_0.1: mean section-mean missed 0.008--0.041, share of resplits with section mean above alpha 0\%--4\%, mean share of sections above alpha 0\%--7\%
% resplits tile_crc_0.1: mean section-mean missed 0.074--0.106, share of resplits with section mean above alpha 20\%--53\%, mean share of sections above alpha 16\%--30\%
## distance curve: contiguous block scored alone, labels from inlines <= cut - gap
% gap (inlines) | K | block salt tiles | zero-shot 0.5 missed | fine-tuned 0.5 missed | tile RCPS missed (draws above alpha; trivial) | tile RCPS precision | section CRC missed | tile CRC missed
% 1 | 99 | 41 | 0.973 | 0.590--0.768 | 0.008--0.283 (5 of 10; 0) | 0.23--0.44 | 0.127--0.544 | 0.157--0.574
% 51 | 73 | 41 | 0.973 | 0.616--0.810 | 0.035--0.186 (2 of 10; 0) | 0.23--0.35 | 0.309--0.589 | 0.294--0.552
% 101 | 55 | 41 | 0.973 | 0.539--0.716 | 0.000 (0 of 10; 10) | 0.11 | 0.212--0.433 | 0.201--0.528
## e36 random tile split (training-volume labels)
% K = 100: calibration salt tiles sharing samples with fine-tuning tiles 29--33; RCPS missed on test volumes 0.026--0.102, threshold 0.114--0.128
% K = 164: calibration salt tiles sharing samples with fine-tuning tiles 50--56; RCPS missed on test volumes 0.049--0.089, threshold 0.148--0.165
## e47 adaptation under synthetic shift on TGS (tgs_shift_adapt_10draws); TGS RCPS threshold 0.107
\multicolumn{7}{l}{\emph{random_noise}} \\
No labels, TGS threshold & 0.107 & 0.287 & -- & 0.48 & 1.56 & 0.38 \\
$K = 50$, fine-tuned, RCPS & 0.000 & 0.000 & 0\% & 0.24--0.25 & 2.4--2.6 & 0.118--0.130 & -- \\
%   median missed 0.000, draws above alpha 0 of 10, median precision 0.24, n = 10
% K = 50: calibration salt 15; resplit mean missed RCPS 0.000, CRC 0.056--0.072; clean mAP held-out before 0.80--0.82 after 0.79--0.80; shifted mAP at 0.5 before 0.45--0.47; monitor FA n=25 0.000--0.010, clean alarms n=25 0.42--0.97
$K = 100$, no fine-tuning, RCPS & 0.031--0.045 & 0.001--0.037 & 0\%--2\% & 0.28--0.32 & 2.3--2.5 & 0.108--0.127 & -- \\
%   median missed 0.006, draws above alpha 0 of 10, median precision 0.29, n = 10
$K = 100$, fine-tuned, threshold 0.5 & 0.500 & 0.292--0.401 & -- & 0.82--0.88 & 0.7--0.9 & 0.655--0.701 & -- \\
%   median missed 0.340, draws above alpha 10 of 10, median precision 0.86, n = 10
$K = 100$, fine-tuned, RCPS & 0.005--0.157 & 0.000--0.106 & 0\%--4\% & 0.32--0.63 & 1.3--2.1 & 0.151--0.590 & -- \\
%   median missed 0.011, draws above alpha 1 of 10, median precision 0.38, n = 10
$K = 100$, fine-tuned, CRC & 0.047--0.337 & 0.034--0.259 & 25\%--32\% & 0.45--0.79 & 1.0--1.6 & 0.230--0.673 & -- \\
%   median missed 0.084, draws above alpha 2 of 10, median precision 0.57, n = 10
$K = 100$, position prior, RCPS & 0.061--0.204 & 0.000--0.029 & 0\% & 0.24--0.25 & 2.5--2.6 & 0.109--0.133 & -- \\
%   median missed 0.001, draws above alpha 0 of 10, median precision 0.24, n = 10
% K = 100: calibration salt 31; resplit mean missed RCPS 0.016--0.026, CRC 0.078--0.086; clean mAP held-out before 0.79--0.82 after 0.78--0.81; shifted mAP at 0.5 before 0.45--0.47; monitor FA n=25 0.000--0.066, clean alarms n=25 0.85--1.00
\multicolumn{7}{l}{\emph{band_A0.1_L4}} \\
No labels, TGS threshold & 0.107 & 0.364 & -- & 0.49 & 1.31 & 0.31 \\
$K = 50$, fine-tuned, RCPS & 0.000 & 0.000 & 0\% & 0.24--0.25 & 2.4--2.5 & 0.121--0.132 & -- \\
%   median missed 0.000, draws above alpha 0 of 10, median precision 0.24, n = 10
% K = 50: calibration salt 15; resplit mean missed RCPS 0.000, CRC 0.057--0.071; clean mAP held-out before 0.80--0.82 after 0.78--0.80; shifted mAP at 0.5 before 0.42; monitor FA n=25 0.000--0.006, clean alarms n=25 0.44--0.99
$K = 100$, no fine-tuning, RCPS & 0.037--0.068 & 0.000--0.113 & 0\%--2\% & 0.26--0.35 & 2.1--2.6 & 0.092--0.131 & -- \\
%   median missed 0.008, draws above alpha 1 of 10, median precision 0.29, n = 10
$K = 100$, fine-tuned, threshold 0.5 & 0.500 & 0.313--0.419 & -- & 0.84--0.93 & 0.8--0.9 & 0.659--0.714 & -- \\
%   median missed 0.358, draws above alpha 10 of 10, median precision 0.87, n = 10
$K = 100$, fine-tuned, RCPS & 0.003--0.168 & 0.000--0.087 & 0\%--4\% & 0.30--0.59 & 1.4--2.2 & 0.138--0.543 & -- \\
%   median missed 0.007, draws above alpha 0 of 10, median precision 0.39, n = 10
$K = 100$, fine-tuned, CRC & 0.055--0.247 & 0.022--0.193 & 26\%--34\% & 0.45--0.71 & 1.2--1.7 & 0.234--0.622 & -- \\
%   median missed 0.084, draws above alpha 2 of 10, median precision 0.59, n = 10
$K = 100$, position prior, RCPS & 0.142--0.224 & 0.000--0.009 & 0\% & 0.23--0.25 & 2.4--2.7 & 0.111--0.131 & -- \\
%   median missed 0.002, draws above alpha 0 of 10, median precision 0.24, n = 10
% K = 100: calibration salt 31; resplit mean missed RCPS 0.018--0.024, CRC 0.074--0.086; clean mAP held-out before 0.80--0.82 after 0.78--0.81; shifted mAP at 0.5 before 0.40--0.43; monitor FA n=25 0.000--0.012, clean alarms n=25 0.70--0.99
## e58 survey monitor on F3 (clean protocol)
{"random_all_588": {"n_batches": 500, "alarm_rate": 1.0}, "test1_inline": {"n_tiles": 101, "n_sections": 20, "contiguous": {"n_windows": 52, "alarm_rate": 1.0, "alarms": 52, "sections_per_window_mean": 10.615384615384615}, "random": {"n_batches": 500, "alarm_rate": 1.0}}, "test1_crossline": {"n_tiles": 50, "n_sections": 27, "contiguous": {"n_windows": 1, "alarm_rate": 1.0, "alarms": 1, "sections_per_window_mean": 27.0}, "random": {"n_batches": 500, "alarm_rate": 1.0}}, "test2_inline": {"n_tiles": 54, "n_sections": 30, "contiguous": {"n_windows": 5, "alarm_rate": 1.0, "alarms": 5, "sections_per_window_mean": 28.8}, "random": {"n_batches": 500, "alarm_rate": 1.0}}, "test2_crossline": {"n_tiles": 79, "n_sections": 19, "contiguous": {"n_windows": 30, "alarm_rate": 1.0, "alarms": 30, "sections_per_window_mean": 13.333333333333334}, "random": {"n_batches": 500, "alarm_rate": 1.0}}, "train_inline": {"n_tiles": 164, "n_sections": 35, "contiguous": {"n_windows": 115, "alarm_rate": 1.0, "alarms": 115, "sections_per_window_mean": 10.71304347826087}, "random": {"n_batches": 500, "alarm_rate": 1.0}}, "train_crossline": {"n_tiles": 140, "n_sections": 48, "contiguous": {"n_windows": 91, "alarm_rate": 1.0, "alarms": 91, "sections_per_window_mean": 13.846153846153847}, "random": {"n_batches": 500, "alarm_rate": 1.0}}}
