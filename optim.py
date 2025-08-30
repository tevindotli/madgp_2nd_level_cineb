# Copyright 2022 The mad-GP Authors
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Optional

from madgp.geoopt.energy_force_internal_geo_opt import EnergyForceInternalGPPESGeoOpt
from madgp.geoopt.force_internal_geo_opt import ForceInternalGPPESGeoOpt

from madgp.gplib.energy_force_internal_gp_pes import EnergyForceInternalGPPES
from madgp.gplib.force_internal_gp_pes import ForceInternalGPPES

from madgp.gplib.gp_pes import GPPES
from madgp.gplib.energy_gp_pes import EnergyGPPES
from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
from madgp.gplib.force_gp_pes import ForceGPPES
from madgp.geoopt.geo_opt import GeoOpt
from madgp.geoopt.energy_geo_opt import EnergyGPPESGeoOpt
from madgp.geoopt.energy_force_geo_opt import EnergyForceGPPESGeoOpt
from madgp.geoopt.force_geo_opt import ForceGPPESGeoOpt


def create_optimizer(gp: GPPES,
                     update_prior_strategy: str = 'maximum',
                     adaptive_length_scale: bool = False,
                     max_kernel_size: int = 0,
                     f_inc_cholesky: bool = False,
                     f_reorient: bool = False,
                     trajectory=None,
                     delocalize=True,
                     length_coeff=1.0,
                     maxretry=30,
                     save_restart: Optional[str] = None
                     ) -> GeoOpt:
    """Creates a geometry optimizer from a GP PES surrogate.

    Args:
        gp (GPPES): EnergyGPPES | EnergyForceGPPES | ForceGPPES
        update_prior_strategy (str, optional): [description]. Defaults to
            'maximum'.
        adaptive_length_scale (bool, optional): Set to True to get an adaptive
            length scale.
        max_kernel_size (int, optional): Set the maximum number of points to
            keep during a geometry optimization
        save_restart: Optional[str] = None: Set the file to save the restart
    Raises:
        NameError: [description]

    Returns:
        GeoOpt: A geometry optimizer based on a gp.
    """

    if isinstance(gp, EnergyGPPES):
        return EnergyGPPESGeoOpt(gp,
                                 update_prior_strategy=update_prior_strategy,
                                 adaptive_length_scale=adaptive_length_scale,
                                 max_kernel_size=max_kernel_size,
                                 f_inc_cholesky=f_inc_cholesky,
                                 f_reorient=f_reorient,
                                 trajectory=trajectory,
                                 save_restart=save_restart)
    elif isinstance(gp, EnergyForceGPPES):
        return EnergyForceGPPESGeoOpt(gp,
                                      update_prior_strategy=update_prior_strategy,
                                      adaptive_length_scale=adaptive_length_scale,
                                      max_kernel_size=max_kernel_size,
                                      f_inc_cholesky=f_inc_cholesky,
                                      f_reorient=f_reorient,
                                      trajectory=trajectory,
                                      maxretry=maxretry,
                                      save_restart=save_restart)
    elif isinstance(gp, ForceGPPES):
        return ForceGPPESGeoOpt(gp,
                                update_prior_strategy=update_prior_strategy,
                                adaptive_length_scale=adaptive_length_scale,
                                max_kernel_size=max_kernel_size,
                                f_inc_cholesky=f_inc_cholesky,
                                f_reorient=f_reorient,
                                trajectory=trajectory,
                                save_restart=save_restart)
    elif isinstance(gp, EnergyForceInternalGPPES):
        return EnergyForceInternalGPPESGeoOpt(gp,
                                update_prior_strategy=update_prior_strategy,
                                adaptive_length_scale=adaptive_length_scale,
                                max_kernel_size=max_kernel_size,
                                f_inc_cholesky=f_inc_cholesky,
                                f_reorient=f_reorient,
                                trajectory=trajectory,
                                delocalize=delocalize,
                                length_coeff=length_coeff,
                                maxretry=maxretry,
                                save_restart=save_restart)

    elif isinstance(gp, ForceInternalGPPES):
        return ForceInternalGPPESGeoOpt(gp,
                                update_prior_strategy=update_prior_strategy,
                                adaptive_length_scale=adaptive_length_scale,
                                max_kernel_size=max_kernel_size,
                                f_inc_cholesky=f_inc_cholesky,
                                f_reorient=f_reorient,
                                trajectory=trajectory,
                                delocalize=delocalize)
    else:
        raise NameError(f'Gaussian process {type(gp)} not supported')
