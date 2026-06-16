# ICM Visual SLAM — Fusing Direct and Indirect Visual Odometry

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Paper](https://img.shields.io/badge/Paper-MDPI%20WEVJ-blue)](https://doi.org/10.3390/wevj16090510)

This repository contains the source code associated with the following publication:

> **Gaia, J., Gimenez, J., Orosco, E., Rossomando, F., Soria, C., & Ulloa-Vásquez, F. (2025).**
> *Fusing Direct and Indirect Visual Odometry for SLAM: An ICM-Based Framework.*
> *World Electric Vehicle Journal, 16*(9), 510.
> https://doi.org/10.3390/wevj16090510

---

## Overview

This framework proposes a modular architecture that fuses the outputs of **direct** and **feature-based (indirect)** visual odometry methods using **Iterated Conditional Modes (ICM)** — an efficient iterative optimization algorithm that maximizes the posterior probability in Markov Random Fields (MRFs).

Key features:
- Fusion of direct and indirect visual odometry within a unified probabilistic framework
- Uncertainty-aware adaptive gain adjustment for robustness in visually degraded scenarios
- 6-DoF pose estimation and local/global map construction
- Validated on the **TUM RGB-D** benchmark dataset and real-world indoor/outdoor environments
- Tested on an **electric vehicle** platform


## Citation

If you use this code in your research, **please cite the associated paper**:

### BibTeX

```bibtex
@article{gaia2025icmslam,
  author    = {Gaia, Jeremias and Gimenez, Javier and Orosco, Eugenio and
               Rossomando, Francisco and Soria, Carlos and Ulloa-Vásquez, Fernando},
  title     = {Fusing Direct and Indirect Visual Odometry for {SLAM}: An {ICM}-Based Framework},
  journal   = {World Electric Vehicle Journal},
  volume    = {16},
  number    = {9},
  pages     = {510},
  year      = {2025},
  publisher = {MDPI},
  doi       = {10.3390/wevj16090510},
  url       = {https://www.mdpi.com/2032-6653/16/9/510}
}
```

### APA

Gaia, J., Gimenez, J., Orosco, E., Rossomando, F., Soria, C., & Ulloa-Vásquez, F. (2025). Fusing direct and indirect visual odometry for SLAM: An ICM-based framework. *World Electric Vehicle Journal*, *16*(9), 510. https://doi.org/10.3390/wevj16090510

---

## License

This project is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license —
consistent with the open-access license of the associated publication.

You are free to use, adapt, and redistribute this code, provided that **appropriate credit is given**
and a link to the license is included. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions regarding this code, please contact the corresponding author:

**Jeremias Gaia** — Instituto de Automática, Universidad Nacional de San Juan (UNSJ) – CONICET, Argentina.

*For questions about the paper itself, refer to the published article at the DOI above.*
