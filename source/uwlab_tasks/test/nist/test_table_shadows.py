# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of the near-table shadow config."""

from types import SimpleNamespace

from newton._src.render.types import RenderConfig

from uwlab_tasks.manager_based.manipulation.nist.utils.table_shadows import shadows_near_table_only, table_shadow_config


def test_config_keeps_the_stock_settings_and_gets_its_own_cache_key():
    stock = RenderConfig(enable_shadows=True, enable_textures=False, max_distance=3.0)
    switched = table_shadow_config(stock, 0.25)
    assert switched.shadow_below_z == 0.25
    assert (switched.enable_shadows, switched.enable_textures, switched.max_distance) == (True, False, 3.0)
    assert switched != stock and stock != switched
    assert table_shadow_config(stock, 0.25) == switched and table_shadow_config(stock, 0.5) != switched


def test_off_touches_nothing():
    with shadows_near_table_only(SimpleNamespace(), enabled=False) as below_z:
        assert below_z is None
