# ICM Visual SLAM — Fusing Direct and Indirect Visual Odometry

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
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

---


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

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

You are free to use, modify, and distribute this code, provided that any derivative work is also
distributed under the **same GPL-3.0 license** and that the **source code is made publicly available**.
See the [LICENSE](LICENSE) file for full details, or visit https://www.gnu.org/licenses/gpl-3.0.html.

> **Academic use:** Although the GPL-3.0 does not formally require citation, if you use this code
> in academic work, please cite the associated paper (see [Citation](#citation) section above).
> This helps support open research and gives proper credit to the authors.

---
## Disclaimer

This repository is provided **as-is** for the benefit of the scientific community,
as a companion to the associated publication. The authors make no guarantees regarding
the correctness, completeness, or fitness of this code for any particular purpose.

> ⚠️ **No maintenance or support is provided.** This repository will not be actively
> maintained after its initial release. Issues and pull requests may not be reviewed
> or addressed.

Use of this code is entirely at your own risk. The authors accept no responsibility
for any consequences arising from its use.

## Contact

For questions regarding this code, please contact the corresponding author:

**Jeremias Gaia** — Instituto de Automática, Universidad Nacional de San Juan (UNSJ) – CONICET, Argentina.

*For questions about the paper itself, refer to the published article at the DOI above.*


