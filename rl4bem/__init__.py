from gymnasium.envs.registration import register

register(
    id='LivingLabEnv-v0',
    entry_point='rl4bem.envs:LivingLabEnv',
    kwargs={
        "inactive_observations": [
            "minute",
            "day_of_week",
            "day_of_month",
            "day_of_year",
            "month",
            "indoor_relative_humidity",
            "outdoor_relative_humidity",
            "wind_speed",
            "direct_normal_irradiance",
            "diffuse_horizontal_irradiance",
            "global_horizontal_irradiance",
            "occupant_count",
            "cop_air",
            "cop_water",
            "electricity_pricing",
            "energy_from_heat_pump",
            "net_electricity_consumption_cost"
        ],
        "periodic_observations_metadata": {
            "minute": [
                1,
                61
            ],
            "hour": [
                0,
                24
            ],
            "day_of_week": [
                1,
                8
            ],
            "day_of_month": [
                1,
                32
            ],
            "day_of_year": [
                1,
                366
            ],
            "month": [
                1,
                13
            ]
        },
        "active_observations": [
            "hour",
            "indoor_dry_bulb_temperature",
            "outdoor_dry_bulb_temperature",
            "indoor_dry_bulb_temperature_setpoint",
            "comfort_band",
            "underground_temperature",
            "active_source",
            "thermal_demand",
            "thermal_battery_soc",
            "energy_from_battery",
            "net_electricity_consumption"
        ],
        "observations_metadata": {
            "indoor_dry_bulb_temperature": [
                -20.0,
                60.0
            ],
            "indoor_relative_humidity": [
                0.0,
                100.0
            ],
            "outdoor_dry_bulb_temperature": [
                None,
                None
            ],
            "outdoor_relative_humidity": [
                None,
                None
            ],
            "wind_speed": [
                None,
                None
            ],
            "direct_normal_irradiance": [
                None,
                None
            ],
            "diffuse_horizontal_irradiance": [
                None,
                None
            ],
            "global_horizontal_irradiance": [
                None,
                None
            ],
            "occupant_count": [
                None,
                None
            ],
            "indoor_dry_bulb_temperature_setpoint": [
                None,
                None
            ],
            "comfort_band": [
                None,
                None
            ],
            "underground_temperature": [
                None,
                None
            ],
            "cop_air": [
                None,
                None
            ],
            "cop_water": [
                None,
                None
            ],
            "electricity_pricing": [
                None,
                None
            ],
            "active_source": [
                None,
                None
            ],
            "thermal_demand": [
                None,
                None
            ],
            "thermal_battery_soc": [
                None,
                None
            ],
            "energy_from_heat_pump": [
                None,
                None
            ],
            "energy_from_battery": [
                None,
                None
            ],
            "net_electricity_consumption": [
                None,
                None
            ],
            "net_electricity_consumption_cost": [
                None,
                None
            ]
        },
        "seed": 42,
        "ep_kwargs": {
            "ep_path": "/opt/EnergyPlusV25-2-0",
            "building_idf": "/buildings/envelopes/LivingLabRomeEnvelopeV1.idf",
            "weather_epw": "/weather/ITA_LZ_Roma-Ciampino.AP.162390_TMYx.2011-2025/ITA_LZ_Roma-Ciampino.AP.162390_TMYx.2011-2025.epw",
            "rp_start": {
                "day": 22,
                "month": 7,
                "year": 2025
            },
            "rp_end": {
                "day": 21,
                "month": 8,
                "year": 2025
            },
            "rp_split": {
                "day": 13,
                "month": 8,
                "year": 2025
            }
        },
        "controls_per_hour": 1,
        "heat_pump_cfgs": {
            "class": "HeatPump",
            "attributes": {
                "nominal_power": 1.03,
                "efficiency": 0.25,
                "mode": "cooling",
                "source": "multi",
                "target_temperature": {
                    "cooling": 8.0,
                    "heating": 45.0
                },
                "water_loop": {
                    "class": "FiniteLineGroundLoop",
                    "attributes": {
                        "borehole_depth": 100.0,
                        "soil_alpha": 0.052,
                        "soil_conductivity": 2.0,
                        "borehole_height": 100.0,
                        "borehole_radius": 0.075,
                        "borehole_resistance": 0.1
                    }
                }
            }
        },
        "thermal_battery_cfgs": {
            "class": "ThermalBattery",
            "attributes": {
                "capacity": 1.03,
                "efficiency": 0.95,
                "loss_coef": 1e-05,
                "initial_soc": 1.0
            }
        },
        "thermostat_cfgs": {
            "class": "SimpleThermostat",
            "attributes": {
                "comfort_band": 2.0,
                "schedule_metadata": [
                    {
                        "start": 1,
                        "end": 7,
                        "setpoint": 25.0
                    },
                    {
                        "start": 8,
                        "end": 14,
                        "setpoint": 23.0
                    },
                    {
                        "start": 15,
                        "end": 16,
                        "setpoint": 25.0
                    },
                    {
                        "start": 17,
                        "end": 20,
                        "setpoint": 23.0
                    },
                    {
                        "start": 21,
                        "end": 24,
                        "setpoint": 25.0
                    }
                ]
            }
        },
        "occupancy_cfgs": {
            "class": "SimpleOccupancy",
            "attributes": {
                "schedule_metadata": [
                    {
                        "start": 1,
                        "end": 7,
                        "occupant_count": 0
                    },
                    {
                        "start": 8,
                        "end": 12,
                        "occupant_count": 1
                    },
                    {
                        "start": 13,
                        "end": 14,
                        "occupant_count": 2
                    },
                    {
                        "start": 15,
                        "end": 20,
                        "occupant_count": 1
                    },
                    {
                        "start": 21,
                        "end": 22,
                        "occupant_count": 2
                    },
                    {
                        "start": 23,
                        "end": 24,
                        "occupant_count": 0
                    }
                ]
            }
        },
        "pricing": {
            "class": "TimeSeriesPricing",
            "attributes": {
                "path": "/pricing/ITA_PUN_2025_kWh.csv"
            }
        },
        "periodic_normalization": True,
        "reward_fn": {
            "class": "ComposeRewardFunction",
            "attributes": {
                "functions": [
                    {
                        "class": "ComfortRewardFunction"
                    },
                    {
                        "class": "COPBonusFunction"
                    },
                    {
                        "class": "ThermalBatteryUsageFunction"
                    }
                ],
                "coefficients": [
                    1.0,
                    10.0,
                    1.0
                ]
            }
        }
    }
)