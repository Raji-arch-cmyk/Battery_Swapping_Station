from __future__ import annotations

import math

import pytest
import simpy

from simulation import (
    BatteryTypeConfig,
    BatterySwappingStation,
    SimulationResult,
    StationConfig,
    all_passed,
    charging,
    default_station_config,
    get_scenario,
    run_simulation,
    run_verification,
)


def _manual_config(
    initial_inventory: int,
    charging_slots: int,
    charging_duration_hours: float,
    duration_hours: float = 2.0,
    storage_capacity: int | None = None,
    ready_level: float = 0.8,
    transaction_capacity: int = 1,
) -> StationConfig:
    config = StationConfig(
        battery_types={
            'A': BatteryTypeConfig(
                name='A',
                initial_inventory=initial_inventory,
                arrival_rate_per_hour=0.0,
                charging_slots=charging_slots,
                charging_duration_hours=charging_duration_hours,
                storage_capacity=storage_capacity if storage_capacity is not None else max(initial_inventory, charging_slots),
            )
        },
        transaction_capacity=transaction_capacity,
        transaction_duration_minutes=5.0,
        total_charging_slots=charging_slots,
        minimum_ready_charge_level=ready_level,
        operating_start_hour=8.0,
        operating_duration_hours=duration_hours,
    )
    config.validate()
    return config


def _manual_charging_result(config: StationConfig, jobs: int) -> SimulationResult:
    env = simpy.Environment()
    station = BatterySwappingStation(env=env, config=config, demand_multiplier=1.0, seed=1, record_events=True)
    for index in range(jobs):
        env.process(charging(env, station, 'A', f'A-{index + 1:04d}'))
    env.run(until=station.finished)
    return station.build_result(get_scenario('normal'))


def test_default_configuration_separates_storage_from_charging() -> None:
    config = default_station_config()
    config.validate()
    assert config.total_storage_capacity > config.total_charging_slots
    assert all(item.storage_capacity > item.charging_slots for item in config.battery_types.values())


def test_invalid_capacity_slots_storage_and_ready_level_are_rejected() -> None:
    config = _manual_config(2, 1, 1.0)
    config.battery_types['A'].capacity_kwh = 0.0
    with pytest.raises(ValueError, match='capacity_kwh'):
        config.validate()
    config.battery_types['A'].capacity_kwh = 1.0
    config.total_charging_slots = 2
    with pytest.raises(ValueError, match='total_charging_slots'):
        config.validate()
    config.total_charging_slots = 1
    config.battery_types['A'].storage_capacity = 1
    with pytest.raises(ValueError, match='storage_capacity'):
        config.validate()
    config.battery_types['A'].storage_capacity = 2
    config.minimum_ready_charge_level = 0.0
    with pytest.raises(ValueError, match='minimum_ready_charge_level'):
        config.validate()


def test_replication_passes_all_structural_checks() -> None:
    result = run_simulation(default_station_config(), get_scenario('normal'), seed=11)
    checks = run_verification(result)
    assert all_passed(checks), [check.detail for check in checks if not check.passed]
    assert result.all_conservation_ok
    assert result.all_storage_ok
    assert result.simulation_end_minute <= result.closing_minute + 1e-09


def test_unmet_demand_occurs_only_when_ready_stock_is_empty() -> None:
    result = run_simulation(default_station_config(), get_scenario('high'), seed=23)
    for row in result.type_results.values():
        assert row['initial_inventory'] >= 0
        assert row['ending_inventory'] >= 0
        for event in row['lost_events']:
            assert event['inventory_at_arrival'] == 0
    assert result.total_unmet_demand == sum(row['lost'] for row in result.type_results.values())


def test_battery_types_remain_compatible() -> None:
    config = default_station_config()
    result = run_simulation(config, get_scenario('normal'), seed=31)
    for event in result.events:
        name = event.get('battery_type')
        customer_id = event.get('customer_id')
        if name is not None:
            assert name in config.battery_types
            if customer_id is not None:
                assert customer_id.startswith(name)


def test_customers_leave_before_returned_batteries_finish_charging() -> None:
    result = run_simulation(default_station_config(), get_scenario('normal'), seed=11, record_events=True)
    exchanges = {event['customer_id']: event['time'] for event in result.events if event['event'] == 'transaction_end'}
    charged = {event['customer_id']: event['time'] for event in result.events if event['event'] == 'charging_end'}
    shared = set(exchanges) & set(charged)
    assert shared
    assert all(charged[customer_id] >= exchanges[customer_id] for customer_id in shared)


def test_charging_concurrency_and_internal_queue_are_measured() -> None:
    config = _manual_config(initial_inventory=3, charging_slots=1, charging_duration_hours=1.5)
    result = _manual_charging_result(config, jobs=3)
    row = result.type_results['A']
    assert row['max_charging_in_use'] <= 1
    assert row['charging_completed'] == 1
    assert row['currently_charging_at_end'] == 1
    assert row['waiting_for_charging_at_end'] == 1
    assert row['unfinished_charging'] == 2
    assert row['average_charging_queue_length'] > 0.0
    assert result.average_charging_queue_length > 0.0


def test_minimum_ready_charge_level_controls_charging_completion_time() -> None:
    config = _manual_config(initial_inventory=0, charging_slots=1, charging_duration_hours=1.0, duration_hours=1.0, ready_level=0.5)
    result = _manual_charging_result(config, jobs=1)
    row = result.type_results['A']
    assert row['ready_charge_minutes'] == pytest.approx(30.0)
    assert row['charging_completed'] == 1
    assert any(event['event'] == 'charging_end' and math.isclose(event['time'], 30.0) for event in result.events)


def test_exchange_ports_are_not_exceeded() -> None:
    config = _manual_config(initial_inventory=4, charging_slots=1, charging_duration_hours=0.5, duration_hours=1.0, transaction_capacity=2)
    config.battery_types['A'].arrival_rate_per_hour = 120.0
    config.validate()
    result = run_simulation(config, get_scenario('normal'), seed=7)
    assert result.max_transaction_in_use <= 2
    assert result.transaction_utilization <= 1.0 + 1e-09


def test_metric_equations_use_simulation_counts() -> None:
    config = _manual_config(initial_inventory=1, charging_slots=2, charging_duration_hours=1.0, duration_hours=10.0, storage_capacity=4)
    row = {
        'initial_inventory': 1,
        'storage_capacity': 4,
        'empty_compartments': 3,
        'capacity_kwh': 1.0,
        'arrivals': 10,
        'served': 7,
        'lost': 3,
        'unmet_demand': 3,
        'ending_inventory': 1,
        'unfinished_reserved': 0,
        'unfinished_transaction': 0,
        'unfinished_charging': 0,
        'currently_charging_at_end': 0,
        'waiting_for_charging_at_end': 0,
        'average_charging_queue_length': 0.4,
        'battery_availability_rate': 70.0,
        'charging_completed': 7,
        'charging_slots': 2,
        'charging_duration_hours': 1.0,
        'ready_charge_minutes': 48.0,
        'minimum_ready_charge_level': 0.8,
        'charging_busy_minutes': 96.0,
        'charging_utilization': 96.0 / (2 * 600.0),
        'charging_capacity_utilization': 96.0 / (2 * 600.0) * 100.0,
        'average_waiting_time_minutes': 4.0,
        'waiting_customers_measured': 7,
        'max_charging_in_use': 2,
        'conservation_ok': True,
        'storage_ok': True,
        'batteries_accounted_for': 1,
        'live_reserved_at_end': 0,
        'live_in_transaction_at_end': 0,
        'live_charging_at_end': 0,
        'completed_charging_durations': [48.0] * 7,
        'transaction_durations': [5.0] * 7,
        'lost_events': [],
    }
    result = SimulationResult(
        scenario_key='normal',
        scenario_label='Normal demand',
        demand_multiplier=1.0,
        seed=1,
        config=config,
        closing_minute=600.0,
        simulation_end_minute=600.0,
        transaction_busy_minutes=35.0,
        max_transaction_in_use=1,
        type_results={'A': row},
    )
    assert result.service_level == pytest.approx(0.7)
    assert result.battery_availability_rate == pytest.approx(70.0)
    assert result.total_unmet_demand == 3
    assert result.charging_capacity_utilization == pytest.approx(8.0)
    assert result.average_charging_queue_length == pytest.approx(0.4)
    assert result.storage_utilization == pytest.approx(0.25)


def test_zero_demand_makes_bar_zero() -> None:
    config = _manual_config(initial_inventory=1, charging_slots=1, charging_duration_hours=1.0)
    result = SimulationResult(
        scenario_key='normal',
        scenario_label='Normal demand',
        demand_multiplier=1.0,
        seed=1,
        config=config,
        closing_minute=120.0,
        simulation_end_minute=120.0,
        transaction_busy_minutes=0.0,
        max_transaction_in_use=0,
        type_results={},
    )
    assert result.battery_availability_rate == 0.0
    assert result.service_level is None


def test_same_seed_reproduces_identical_results() -> None:
    config = _manual_config(initial_inventory=4, charging_slots=1, charging_duration_hours=0.5, duration_hours=1.0)
    config.battery_types['A'].arrival_rate_per_hour = 120.0
    config.validate()
    first = run_simulation(config, get_scenario('normal'), seed=99, record_events=True)
    second = run_simulation(config, get_scenario('normal'), seed=99, record_events=True)
    assert first.to_flat_dict() == second.to_flat_dict()
    assert first.events == second.events
