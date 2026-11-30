"""Simulation engine for the automated battery-swapping cabinet study.

This module contains configuration, the SimPy discrete-event engine,
verification checks, performance metrics, and export helpers. It has no
Streamlit or Plotly imports and can be used independently of the dashboard.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import simpy

VALID_CLASSIFICATIONS = ('Assumed', 'Literature-based', 'Observed', 'Verified')
PARAMETER_RULES: Dict[str, Dict[str, Any]] = {
    'initial_inventory': {'unit': 'batteries', 'min': 0, 'max': 1000, 'dtype': 'int'},
    'storage_capacity': {'unit': 'compartments', 'min': 1, 'max': 1000, 'dtype': 'int'},
    'arrival_rate_per_hour': {'unit': 'motorcycles/hour', 'min': 0.0, 'max': 500.0, 'dtype': 'float'},
    'charging_slots': {'unit': 'slots', 'min': 1, 'max': 100, 'dtype': 'int'},
    'charging_duration_hours': {'unit': 'hours (full charge)', 'min': 0.01, 'max': 48.0, 'dtype': 'float'},
    'battery_capacity_kwh': {'unit': 'kWh', 'min': 0.01, 'max': 100.0, 'dtype': 'float'},
    'minimum_ready_charge_level': {'unit': 'fraction', 'min': 0.01, 'max': 1.0, 'dtype': 'float'},
    'transaction_capacity': {'unit': 'exchange ports', 'min': 1, 'max': 20, 'dtype': 'int'},
    'transaction_duration_minutes': {'unit': 'minutes', 'min': 0.1, 'max': 240.0, 'dtype': 'float'},
    'total_charging_slots': {'unit': 'slots', 'min': 1, 'max': 1000, 'dtype': 'int'},
    'operating_start_hour': {'unit': 'hour of day (0-24)', 'min': 0.0, 'max': 24.0, 'dtype': 'float'},
    'operating_duration_hours': {'unit': 'hours', 'min': 0.1, 'max': 24.0, 'dtype': 'float'},
    'demand_multiplier': {'unit': 'multiplier', 'min': 0.01, 'max': 10.0, 'dtype': 'float'},
}


@dataclass(frozen=True)
class ParameterRecord:
    parameter: str
    battery_type: str
    value: float
    unit: str
    classification: str
    source: str
    notes: str = ''

    def __post_init__(self) -> None:
        if self.classification not in VALID_CLASSIFICATIONS:
            raise ValueError(f'Invalid classification {self.classification!r}. Use one of {VALID_CLASSIFICATIONS}.')
        if not math.isfinite(float(self.value)):
            raise ValueError(f'Parameter {self.parameter!r} must be a finite number.')


@dataclass
class BatteryTypeConfig:
    name: str
    initial_inventory: int
    arrival_rate_per_hour: float
    charging_slots: int
    charging_duration_hours: float
    storage_capacity: int
    capacity_kwh: float = 1.0

    def validate(self) -> None:
        if not self.name:
            raise ValueError('Battery type name cannot be empty.')
        if not isinstance(self.initial_inventory, int) or self.initial_inventory < 0:
            raise ValueError(f'{self.name}: initial_inventory must be a non-negative integer.')
        if not math.isfinite(self.arrival_rate_per_hour) or self.arrival_rate_per_hour < 0:
            raise ValueError(f'{self.name}: arrival_rate_per_hour must be a non-negative number.')
        if not isinstance(self.charging_slots, int) or self.charging_slots < 1:
            raise ValueError(f'{self.name}: charging_slots must be a positive integer.')
        if not math.isfinite(self.charging_duration_hours) or self.charging_duration_hours <= 0:
            raise ValueError(f'{self.name}: charging_duration_hours must be a positive number.')
        if not isinstance(self.storage_capacity, int) or self.storage_capacity < 1:
            raise ValueError(f'{self.name}: storage_capacity must be a positive integer.')
        if self.storage_capacity < self.initial_inventory:
            raise ValueError(f'{self.name}: storage_capacity must hold the initial inventory.')
        if self.storage_capacity < self.charging_slots:
            raise ValueError(f'{self.name}: storage_capacity must be at least charging_slots.')
        if not math.isfinite(self.capacity_kwh) or self.capacity_kwh <= 0:
            raise ValueError(f'{self.name}: capacity_kwh must be a positive number.')

    @property
    def charging_duration_minutes(self) -> float:
        return self.charging_duration_hours * 60.0

    def ready_charge_minutes(self, minimum_ready_charge_level: float) -> float:
        return self.charging_duration_minutes * minimum_ready_charge_level


@dataclass
class StationConfig:
    battery_types: Dict[str, BatteryTypeConfig]
    transaction_capacity: int = 1
    transaction_duration_minutes: float = 5.0
    total_charging_slots: int = 6
    minimum_ready_charge_level: float = 0.8
    operating_start_hour: float = 8.0
    operating_duration_hours: float = 12.0

    def validate(self) -> None:
        if not self.battery_types:
            raise ValueError('At least one battery type must be configured.')
        for battery_type in self.battery_types.values():
            battery_type.validate()
        if not isinstance(self.transaction_capacity, int) or self.transaction_capacity < 1:
            raise ValueError('transaction_capacity must be a positive integer.')
        if not math.isfinite(self.transaction_duration_minutes) or self.transaction_duration_minutes <= 0:
            raise ValueError('transaction_duration_minutes must be a positive number.')
        if not 0.0 < self.minimum_ready_charge_level <= 1.0:
            raise ValueError('minimum_ready_charge_level must be in (0, 1].')
        if not isinstance(self.total_charging_slots, int) or self.total_charging_slots < 1:
            raise ValueError('total_charging_slots must be a positive integer.')
        configured_slots = sum(item.charging_slots for item in self.battery_types.values())
        if configured_slots != self.total_charging_slots:
            raise ValueError(f'Sum of per-type charging slots ({configured_slots}) must equal total_charging_slots ({self.total_charging_slots}).')
        if not 0.0 <= self.operating_start_hour < 24.0:
            raise ValueError('operating_start_hour must be in [0, 24).')
        if not math.isfinite(self.operating_duration_hours) or self.operating_duration_hours <= 0:
            raise ValueError('operating_duration_hours must be a positive number.')

    @property
    def closing_minute(self) -> float:
        return self.operating_duration_hours * 60.0

    @property
    def battery_type_names(self) -> List[str]:
        return list(self.battery_types.keys())

    @property
    def total_initial_inventory(self) -> int:
        return sum(item.initial_inventory for item in self.battery_types.values())

    @property
    def total_storage_capacity(self) -> int:
        return sum(item.storage_capacity for item in self.battery_types.values())

    @property
    def swapping_bay_capacity(self) -> int:
        return self.transaction_capacity

    @property
    def swap_duration_minutes(self) -> float:
        return self.transaction_duration_minutes

    def to_parameter_records(self) -> List[ParameterRecord]:
        assumed_source = 'Preliminary testing assumption (not observed data from Daet)'
        records: List[ParameterRecord] = [
            ParameterRecord('operating_start_hour', 'All', self.operating_start_hour, 'hour of day', 'Assumed', assumed_source, f'{self.operating_start_hour:g}:00 display opening time; simulation clock starts at 0.'),
            ParameterRecord('operating_duration_hours', 'All', self.operating_duration_hours, 'hours', 'Assumed', assumed_source, f'{self.operating_duration_hours:g}-hour operating day.'),
            ParameterRecord('transaction_capacity', 'All', self.transaction_capacity, 'exchange ports', 'Assumed', assumed_source, 'Automated exchange ports that can serve customers in parallel.'),
            ParameterRecord('transaction_duration_minutes', 'All', self.transaction_duration_minutes, 'minutes', 'Assumed', assumed_source, 'Customer exchange transaction time; independent of battery charging time.'),
            ParameterRecord('total_charging_slots', 'All', self.total_charging_slots, 'slots', 'Assumed', assumed_source, f'{self.total_charging_slots} internal charging slots, separate from storage compartments.'),
            ParameterRecord('total_storage_capacity', 'All', self.total_storage_capacity, 'compartments', 'Assumed', assumed_source, 'Total cabinet compartments for charged, reserved, exchanging, and charging batteries.'),
            ParameterRecord('minimum_ready_charge_level', 'All', self.minimum_ready_charge_level, 'fraction', 'Assumed', assumed_source, 'BMS threshold at which a charging battery becomes ready-to-swap.'),
        ]
        for name, battery in self.battery_types.items():
            records.extend([
                ParameterRecord('initial_inventory', name, battery.initial_inventory, 'batteries', 'Assumed', assumed_source, f'Ready charged {name} batteries at opening.'),
                ParameterRecord('storage_capacity', name, battery.storage_capacity, 'compartments', 'Assumed', assumed_source, f'Compartments available for {name} batteries; includes but is not limited to charging slots.'),
                ParameterRecord('arrival_rate_per_hour', name, battery.arrival_rate_per_hour, 'motorcycles/hour', 'Assumed', assumed_source, f'Base Poisson arrival rate for {name} at normal demand.'),
                ParameterRecord('charging_slots', name, battery.charging_slots, 'slots', 'Assumed', assumed_source, f'Active BMS charging slots for {name} batteries.'),
                ParameterRecord('charging_duration_hours', name, battery.charging_duration_hours, 'hours (full charge)', 'Assumed', assumed_source, f'Full 0-100% charging time for {name}; ready time is scaled by the minimum ready charge level.'),
                ParameterRecord('battery_capacity_kwh', name, battery.capacity_kwh, 'kWh', 'Assumed', 'Placeholder assumption; replace with manufacturer specification', f'Battery capacity for {name}; not observed local data.'),
            ])
        return records


def default_station_config() -> StationConfig:
    config = StationConfig(
        battery_types={
            'A': BatteryTypeConfig('A', 12, 2.5, 2, 2.0, 18, 1.0),
            'B': BatteryTypeConfig('B', 10, 1.5, 2, 2.5, 15, 1.0),
            'C': BatteryTypeConfig('C', 8, 1.0, 2, 3.0, 12, 1.0),
        },
        transaction_capacity=1,
        transaction_duration_minutes=5.0,
        total_charging_slots=6,
        minimum_ready_charge_level=0.8,
        operating_start_hour=8.0,
        operating_duration_hours=12.0,
    )
    config.validate()
    return config


def preliminary_parameter_records() -> List[ParameterRecord]:
    return default_station_config().to_parameter_records()


@dataclass(frozen=True)
class DemandScenario:
    key: str
    label: str
    multiplier: float
    description: str

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError('Scenario key cannot be empty.')
        if not math.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError(f'Scenario {self.key!r} multiplier must be positive.')


SCENARIOS: Dict[str, DemandScenario] = {
    'low': DemandScenario('low', 'Low demand', 0.5, 'Arrival rates reduced to 50% of the normal-demand baseline.'),
    'normal': DemandScenario('normal', 'Normal demand', 1.0, 'Baseline arrival rates as configured.'),
    'high': DemandScenario('high', 'High demand', 1.5, 'Arrival rates increased to 150% of the normal-demand baseline.'),
    'peak': DemandScenario('peak', 'Peak demand', 2.0, 'Arrival rates increased to 200% of the normal-demand baseline.'),
}
DEFAULT_SCENARIO_KEY = 'normal'


def get_scenario(key: str) -> DemandScenario:
    try:
        return SCENARIOS[key]
    except KeyError as exc:
        valid = ', '.join(SCENARIOS)
        raise KeyError(f'Unknown scenario {key!r}. Valid scenarios: {valid}') from exc


def list_scenarios() -> List[DemandScenario]:
    return [SCENARIOS[key] for key in ('low', 'normal', 'high', 'peak')]


def scenario_parameter_records() -> List[ParameterRecord]:
    source = 'Scenario design assumption (not observed data from Daet)'
    return [
        ParameterRecord('demand_multiplier', 'All', scenario.multiplier, 'multiplier', 'Assumed', source, f'{scenario.label}: {scenario.description}')
        for scenario in list_scenarios()
    ]


def arrival_generator(env: simpy.Environment, station: 'BatterySwappingStation', battery_type_name: str, rng: np.random.Generator):
    state = station.types[battery_type_name]
    rate_per_minute = state.config.arrival_rate_per_hour * station.demand_multiplier / 60.0
    if rate_per_minute <= 0:
        return
    mean_interarrival = 1.0 / rate_per_minute
    while True:
        interarrival = max(float(rng.exponential(mean_interarrival)), 1e-09)
        if env.now + interarrival >= station.closing_minute:
            break
        yield env.timeout(interarrival)
        if station.closed:
            break
        env.process(customer(env, station, battery_type_name))


def customer(env: simpy.Environment, station: 'BatterySwappingStation', battery_type_name: str):
    process = env.active_process
    station.register(process)
    state = station.types[battery_type_name]
    arrival_time = env.now
    state.arrivals += 1
    customer_id = station.new_customer_id(battery_type_name)
    station.log_event('arrival', customer_id=customer_id, battery_type=battery_type_name, inventory_before=state.inventory)
    try:
        inventory_before_reservation = state.inventory
        if not station.try_reserve(battery_type_name):
            state.lost += 1
            state.lost_events.append({'time_minutes': env.now, 'inventory_at_arrival': inventory_before_reservation})
            station.log_event('unmet_demand', customer_id=customer_id, battery_type=battery_type_name)
            return
        station.log_event('battery_reserved', customer_id=customer_id, battery_type=battery_type_name, inventory_after=state.inventory)
        try:
            with station.transaction_ports.request() as request:
                yield request
                station.max_transaction_in_use = max(station.max_transaction_in_use, station.transaction_ports.count)
                wait_minutes = env.now - arrival_time
                state.waiting_times.append(wait_minutes)
                state.reserved -= 1
                state.in_transaction += 1
                transaction_start = env.now
                station.log_event('transaction_start', customer_id=customer_id, battery_type=battery_type_name, wait_minutes=wait_minutes)
                try:
                    yield env.timeout(station.transaction_duration_minutes)
                except simpy.Interrupt:
                    station.transaction_busy_minutes += env.now - transaction_start
                    state.in_transaction -= 1
                    state.unfinished_transaction += 1
                    station.log_event('transaction_interrupted', customer_id=customer_id, battery_type=battery_type_name)
                    return
                station.transaction_busy_minutes += env.now - transaction_start
                state.transaction_durations.append(env.now - transaction_start)
                state.in_transaction -= 1
                state.served += 1
                station.log_event('transaction_end', customer_id=customer_id, battery_type=battery_type_name)
                env.process(charging(env, station, battery_type_name, customer_id))
        except simpy.Interrupt:
            state.reserved -= 1
            state.unfinished_reserved += 1
            station.log_event('customer_unfinished', customer_id=customer_id, battery_type=battery_type_name)
    finally:
        station.unregister(process)


def charging(env: simpy.Environment, station: 'BatterySwappingStation', battery_type_name: str, customer_id: str):
    process = env.active_process
    station.register(process)
    state = station.types[battery_type_name]
    ready_minutes = state.config.ready_charge_minutes(station.minimum_ready_charge_level)
    state.charging_in_process += 1
    slot_index = None
    station.log_event('charging_queued', customer_id=customer_id, battery_type=battery_type_name, target_charge_level=station.minimum_ready_charge_level)
    try:
        try:
            with state.charging.request() as request:
                yield request
                slot_index = station.acquire_charging_slot(battery_type_name)
                state.max_charging_in_use = max(state.max_charging_in_use, state.charging.count)
                charging_start = env.now
                station.log_event('charging_start', customer_id=customer_id, battery_type=battery_type_name, slot=slot_index, target_charge_level=station.minimum_ready_charge_level)
                try:
                    yield env.timeout(ready_minutes)
                except simpy.Interrupt:
                    state.charging_busy_minutes += env.now - charging_start
                    state.unfinished_charging += 1
                    station.log_event('charging_interrupted', customer_id=customer_id, battery_type=battery_type_name, slot=slot_index)
                    return
                state.charging_busy_minutes += env.now - charging_start
                state.completed_charging_durations.append(env.now - charging_start)
                state.charging_completed += 1
                state.inventory += 1
                station.log_event('charging_end', customer_id=customer_id, battery_type=battery_type_name, slot=slot_index, target_charge_level=station.minimum_ready_charge_level)
        except simpy.Interrupt:
            state.unfinished_charging += 1
            station.log_event('charging_unfinished_queued', customer_id=customer_id, battery_type=battery_type_name)
    finally:
        if slot_index is not None:
            station.release_charging_slot(battery_type_name, slot_index)
        state.charging_in_process -= 1
        station.unregister(process)


def _charging_queue_metrics(events: List[Dict[str, Any]], name: str, closing_minute: float) -> Dict[str, float]:
    queue = 0
    area = 0.0
    last = 0.0
    waiting_at_end = 0
    charging_at_end = 0
    for event in events:
        time = float(event['time'])
        if event.get('battery_type') != name or time > closing_minute + 1e-9:
            continue
        area += (time - last) * queue
        last = time
        kind = event['event']
        if kind == 'charging_queued':
            queue += 1
        elif kind == 'charging_start':
            queue = max(0, queue - 1)
        elif kind == 'charging_unfinished_queued':
            queue = max(0, queue - 1)
            waiting_at_end += 1
        elif kind == 'charging_interrupted':
            charging_at_end += 1
    area += max(0.0, closing_minute - last) * queue
    average = area / closing_minute if closing_minute > 0 else 0.0
    return {
        'average_charging_queue_length': average,
        'waiting_for_charging_at_end': float(waiting_at_end),
        'currently_charging_at_end': float(charging_at_end),
    }


@dataclass
class BatteryTypeState:
    config: BatteryTypeConfig
    inventory: int
    charging: simpy.Resource
    arrivals: int = 0
    served: int = 0
    lost: int = 0
    reserved: int = 0
    in_transaction: int = 0
    charging_in_process: int = 0
    unfinished_reserved: int = 0
    unfinished_transaction: int = 0
    unfinished_charging: int = 0
    charging_completed: int = 0
    waiting_times: List[float] = field(default_factory=list)
    transaction_durations: List[float] = field(default_factory=list)
    completed_charging_durations: List[float] = field(default_factory=list)
    lost_events: List[Dict[str, Any]] = field(default_factory=list)
    charging_busy_minutes: float = 0.0
    max_charging_in_use: int = 0


class BatterySwappingStation:
    def __init__(self, env: simpy.Environment, config: StationConfig, demand_multiplier: float = 1.0, seed: int = 0, record_events: bool = True) -> None:
        config.validate()
        if not math.isfinite(demand_multiplier) or demand_multiplier <= 0:
            raise ValueError('demand_multiplier must be a positive number.')
        self.env = env
        self.config = config
        self.demand_multiplier = float(demand_multiplier)
        self.seed = int(seed)
        self.record_events = bool(record_events)
        self.closing_minute = config.closing_minute
        self.transaction_duration_minutes = config.transaction_duration_minutes
        self.minimum_ready_charge_level = config.minimum_ready_charge_level
        self.transaction_ports = simpy.Resource(env, capacity=config.transaction_capacity)
        self.transaction_busy_minutes = 0.0
        self.max_transaction_in_use = 0
        self.types: Dict[str, BatteryTypeState] = {
            name: BatteryTypeState(config=battery, inventory=battery.initial_inventory, charging=simpy.Resource(env, capacity=battery.charging_slots))
            for name, battery in config.battery_types.items()
        }
        self.closed = False
        self.active_processes: Dict[simpy.Process, None] = {}
        self.events: List[Dict[str, Any]] = []
        self._customer_counter = 0
        self._charging_slot_pool: Dict[str, List[int]] = {name: list(range(state.config.charging_slots)) for name, state in self.types.items()}
        child_seeds = np.random.SeedSequence(self.seed).spawn(len(self.types))
        self.rngs = {name: np.random.default_rng(child_seed) for name, child_seed in zip(self.types.keys(), child_seeds)}
        self.finished = env.event()
        self._shutdown_process = env.process(self._shutdown())

    def register(self, process: simpy.Process) -> None:
        self.active_processes[process] = None

    def unregister(self, process: simpy.Process) -> None:
        self.active_processes.pop(process, None)

    def rng_for(self, battery_type_name: str) -> np.random.Generator:
        return self.rngs[battery_type_name]

    def new_customer_id(self, battery_type_name: str) -> str:
        self._customer_counter += 1
        return f'{battery_type_name}-{self._customer_counter:04d}'

    def log_event(self, event_type: str, **data: Any) -> None:
        if not self.record_events:
            return
        event = {'time': float(self.env.now), 'event': event_type}
        event.update(data)
        self.events.append(event)

    def acquire_charging_slot(self, battery_type_name: str) -> int:
        pool = self._charging_slot_pool[battery_type_name]
        if not pool:
            raise RuntimeError(f'No free visual charging slot for type {battery_type_name}.')
        return pool.pop(0)

    def release_charging_slot(self, battery_type_name: str, slot_index: int) -> None:
        pool = self._charging_slot_pool[battery_type_name]
        pool.append(int(slot_index))
        pool.sort()

    def _shutdown(self):
        yield self.env.timeout(self.closing_minute)
        self.closed = True
        for process in list(self.active_processes):
            if process.is_alive:
                process.interrupt()
        self.log_event('closing')
        self.finished.succeed()

    def try_reserve(self, battery_type_name: str) -> bool:
        state = self.types[battery_type_name]
        if state.inventory <= 0:
            return False
        state.inventory -= 1
        state.reserved += 1
        return True

    def build_result(self, scenario: DemandScenario) -> 'SimulationResult':
        type_results: Dict[str, Dict[str, Any]] = {}
        for name, state in self.types.items():
            initial = state.config.initial_inventory
            conserved_total = state.inventory + state.reserved + state.in_transaction + state.charging_in_process + state.unfinished_reserved + state.unfinished_transaction + state.unfinished_charging
            queue_metrics = _charging_queue_metrics(self.events, name, self.closing_minute)
            utilization = state.charging_busy_minutes / (state.config.charging_slots * self.closing_minute) if self.closing_minute > 0 else 0.0
            ready_minutes = state.config.ready_charge_minutes(self.minimum_ready_charge_level)
            type_results[name] = {
                'initial_inventory': initial,
                'storage_capacity': state.config.storage_capacity,
                'empty_compartments': state.config.storage_capacity - conserved_total,
                'capacity_kwh': state.config.capacity_kwh,
                'arrivals': state.arrivals,
                'served': state.served,
                'lost': state.lost,
                'unmet_demand': state.lost,
                'ending_inventory': state.inventory,
                'unfinished_reserved': state.unfinished_reserved,
                'unfinished_transaction': state.unfinished_transaction,
                'unfinished_charging': state.unfinished_charging,
                'currently_charging_at_end': int(queue_metrics['currently_charging_at_end']),
                'waiting_for_charging_at_end': int(queue_metrics['waiting_for_charging_at_end']),
                'average_charging_queue_length': queue_metrics['average_charging_queue_length'],
                'battery_availability_rate': state.served / state.arrivals * 100.0 if state.arrivals else 0.0,
                'charging_completed': state.charging_completed,
                'charging_slots': state.config.charging_slots,
                'charging_duration_hours': state.config.charging_duration_hours,
                'ready_charge_minutes': ready_minutes,
                'minimum_ready_charge_level': self.minimum_ready_charge_level,
                'charging_busy_minutes': state.charging_busy_minutes,
                'charging_utilization': utilization,
                'charging_capacity_utilization': utilization * 100.0,
                'average_waiting_time_minutes': fmean(state.waiting_times) if state.waiting_times else None,
                'waiting_customers_measured': len(state.waiting_times),
                'max_charging_in_use': state.max_charging_in_use,
                'conservation_ok': conserved_total == initial,
                'storage_ok': conserved_total <= state.config.storage_capacity,
                'batteries_accounted_for': conserved_total,
                'live_reserved_at_end': state.reserved,
                'live_in_transaction_at_end': state.in_transaction,
                'live_charging_at_end': state.charging_in_process,
                'completed_charging_durations': list(state.completed_charging_durations),
                'transaction_durations': list(state.transaction_durations),
                'lost_events': list(state.lost_events),
            }
        return SimulationResult(
            scenario_key=scenario.key,
            scenario_label=scenario.label,
            demand_multiplier=scenario.multiplier,
            seed=self.seed,
            config=copy.deepcopy(self.config),
            closing_minute=self.closing_minute,
            simulation_end_minute=self.env.now,
            transaction_busy_minutes=self.transaction_busy_minutes,
            max_transaction_in_use=self.max_transaction_in_use,
            type_results=type_results,
            events=list(self.events),
        )


@dataclass
class SimulationResult:
    scenario_key: str
    scenario_label: str
    demand_multiplier: float
    seed: int
    config: StationConfig
    closing_minute: float
    simulation_end_minute: float
    transaction_busy_minutes: float
    max_transaction_in_use: int
    type_results: Dict[str, Dict[str, Any]]
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_arrivals(self) -> int:
        return sum(row['arrivals'] for row in self.type_results.values())

    @property
    def total_served(self) -> int:
        return sum(row['served'] for row in self.type_results.values())

    @property
    def total_lost(self) -> int:
        return sum(row['lost'] for row in self.type_results.values())

    @property
    def service_level(self) -> Optional[float]:
        if self.total_arrivals == 0:
            return None
        return self.total_served / self.total_arrivals

    @property
    def battery_availability_rate(self) -> float:
        if self.total_arrivals == 0:
            return 0.0
        return self.total_served / self.total_arrivals * 100.0

    @property
    def total_unmet_demand(self) -> int:
        return self.total_lost

    @property
    def total_charging_busy_minutes(self) -> float:
        return sum(row['charging_busy_minutes'] for row in self.type_results.values())

    @property
    def charging_utilization(self) -> float:
        if self.closing_minute <= 0 or self.config.total_charging_slots == 0:
            return 0.0
        return self.total_charging_busy_minutes / (self.config.total_charging_slots * self.closing_minute)

    @property
    def charging_capacity_utilization(self) -> float:
        return self.charging_utilization * 100.0

    @property
    def transaction_utilization(self) -> float:
        if self.closing_minute <= 0 or self.config.transaction_capacity == 0:
            return 0.0
        return self.transaction_busy_minutes / (self.config.transaction_capacity * self.closing_minute)

    @property
    def swap_bay_utilization(self) -> float:
        return self.transaction_utilization

    @property
    def average_charging_queue_length(self) -> float:
        values = [row['average_charging_queue_length'] for row in self.type_results.values()]
        return fmean(values) if values else 0.0

    @property
    def waiting_for_charging_at_end(self) -> int:
        return int(sum(row['waiting_for_charging_at_end'] for row in self.type_results.values()))

    @property
    def currently_charging_at_end(self) -> int:
        return int(sum(row['currently_charging_at_end'] for row in self.type_results.values()))

    @property
    def average_waiting_time_minutes(self) -> Optional[float]:
        total_wait = 0.0
        total_customers = 0
        for row in self.type_results.values():
            if row['average_waiting_time_minutes'] is not None:
                total_wait += row['average_waiting_time_minutes'] * row['waiting_customers_measured']
                total_customers += row['waiting_customers_measured']
        if total_customers == 0:
            return None
        return total_wait / total_customers

    @property
    def ending_charged_inventory(self) -> int:
        return sum(row['ending_inventory'] for row in self.type_results.values())

    @property
    def total_initial_inventory(self) -> int:
        return self.config.total_initial_inventory

    @property
    def total_storage_capacity(self) -> int:
        return self.config.total_storage_capacity

    @property
    def empty_compartments(self) -> int:
        return self.total_storage_capacity - self.total_initial_inventory

    @property
    def storage_utilization(self) -> float:
        if self.total_storage_capacity == 0:
            return 0.0
        return self.total_initial_inventory / self.total_storage_capacity

    @property
    def ready_inventory_share(self) -> float:
        if self.total_initial_inventory == 0:
            return 0.0
        return self.ending_charged_inventory / self.total_initial_inventory

    @property
    def unfinished_charging(self) -> int:
        return sum(row['unfinished_charging'] for row in self.type_results.values())

    @property
    def unfinished_reserved_swaps(self) -> int:
        return sum(row['unfinished_reserved'] for row in self.type_results.values())

    @property
    def unfinished_reserved_transactions(self) -> int:
        return self.unfinished_reserved_swaps

    @property
    def unfinished_swaps_in_progress(self) -> int:
        return sum(row['unfinished_transaction'] for row in self.type_results.values())

    @property
    def unfinished_transactions_in_progress(self) -> int:
        return self.unfinished_swaps_in_progress

    @property
    def unfinished_customers(self) -> int:
        return self.unfinished_reserved_swaps + self.unfinished_swaps_in_progress

    @property
    def lost_by_type(self) -> Dict[str, int]:
        return {name: row['lost'] for name, row in self.type_results.items()}

    @property
    def all_conservation_ok(self) -> bool:
        return all(row['conservation_ok'] for row in self.type_results.values())

    @property
    def all_storage_ok(self) -> bool:
        return all(row['storage_ok'] for row in self.type_results.values())

    def to_flat_dict(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            'scenario': self.scenario_key,
            'scenario_label': self.scenario_label,
            'demand_multiplier': self.demand_multiplier,
            'seed': self.seed,
            'total_arrivals': self.total_arrivals,
            'total_served': self.total_served,
            'total_lost': self.total_lost,
            'service_level': self.service_level,
            'battery_availability_rate': self.battery_availability_rate,
            'total_unmet_demand': self.total_unmet_demand,
            'charging_capacity_utilization': self.charging_capacity_utilization,
            'average_charging_queue_length': self.average_charging_queue_length,
            'currently_charging_at_end': self.currently_charging_at_end,
            'waiting_for_charging_at_end': self.waiting_for_charging_at_end,
            'average_waiting_time_minutes': self.average_waiting_time_minutes,
            'transaction_utilization': self.transaction_utilization,
            'charging_utilization': self.charging_utilization,
            'ending_charged_inventory': self.ending_charged_inventory,
            'ready_inventory_share': self.ready_inventory_share,
            'storage_utilization': self.storage_utilization,
            'empty_compartments': self.empty_compartments,
            'unfinished_charging': self.unfinished_charging,
            'unfinished_reserved_swaps': self.unfinished_reserved_swaps,
            'unfinished_transactions_in_progress': self.unfinished_transactions_in_progress,
            'all_conservation_ok': self.all_conservation_ok,
            'all_storage_ok': self.all_storage_ok,
        }
        for name, type_row in self.type_results.items():
            row[f'{name}_arrivals'] = type_row['arrivals']
            row[f'{name}_served'] = type_row['served']
            row[f'{name}_lost'] = type_row['lost']
            row[f'{name}_ending_inventory'] = type_row['ending_inventory']
            row[f'{name}_empty_compartments'] = type_row['empty_compartments']
            row[f'{name}_battery_availability_rate'] = type_row['battery_availability_rate']
            row[f'{name}_charging_capacity_utilization'] = type_row['charging_capacity_utilization']
            row[f'{name}_average_charging_queue_length'] = type_row['average_charging_queue_length']
            row[f'{name}_charging_utilization'] = type_row['charging_utilization']
            row[f'{name}_unfinished_charging'] = type_row['unfinished_charging']
        return row


def run_simulation(config: StationConfig, scenario: DemandScenario, seed: int, record_events: bool = True) -> SimulationResult:
    config.validate()
    env = simpy.Environment()
    station = BatterySwappingStation(env=env, config=config, demand_multiplier=scenario.multiplier, seed=seed, record_events=record_events)
    for battery_type_name in config.battery_type_names:
        env.process(arrival_generator(env, station, battery_type_name, station.rng_for(battery_type_name)))
    env.run(until=station.finished)
    return station.build_result(scenario)


def derive_seed(base_seed: int, replication_index: int) -> int:
    sequence = np.random.SeedSequence([int(base_seed), int(replication_index)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def run_replications(config: StationConfig, scenario: DemandScenario, replications: int = 30, base_seed: int = 2024, record_events: bool = False) -> List[SimulationResult]:
    if replications < 1:
        raise ValueError('replications must be at least 1.')
    return [
        run_simulation(config=config, scenario=scenario, seed=derive_seed(base_seed, index), record_events=record_events)
        for index in range(replications)
    ]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _close(a: float, b: float, tolerance: float = 1e-06) -> bool:
    return math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance)


def run_verification(result: SimulationResult) -> List[CheckResult]:
    checks: List[CheckResult] = []
    problems = []
    for name, row in result.type_results.items():
        for field_name in ('initial_inventory', 'ending_inventory', 'arrivals', 'served', 'lost', 'unfinished_reserved', 'unfinished_transaction', 'unfinished_charging'):
            if row[field_name] < 0:
                problems.append(f'{name}.{field_name}={row[field_name]}')
    checks.append(CheckResult('inventory_and_flows_nonnegative', not problems, 'All inventory and flow counters are nonnegative.' if not problems else 'Negative values: ' + ', '.join(problems)))
    bad_types = [name for name, row in result.type_results.items() if not row['conservation_ok']]
    checks.append(CheckResult('battery_conservation', not bad_types, 'Battery conservation holds for every type.' if not bad_types else 'Conservation failed for: ' + ', '.join(bad_types)))
    bad_storage = [name for name, row in result.type_results.items() if not row['storage_ok'] or row['empty_compartments'] < 0]
    checks.append(CheckResult('storage_capacity', not bad_storage, 'No type exceeds its cabinet storage capacity.' if not bad_storage else 'Storage failed for: ' + ', '.join(bad_storage)))
    bad_accounting = []
    for name, row in result.type_results.items():
        expected = row['served'] + row['lost'] + row['unfinished_reserved'] + row['unfinished_transaction']
        if expected != row['arrivals']:
            bad_accounting.append(f'{name}: arrivals={row["arrivals"]}, accounted={expected}')
    checks.append(CheckResult('arrival_accounting', not bad_accounting, 'All arrivals are served, unmet, or unfinished at closing.' if not bad_accounting else '; '.join(bad_accounting)))
    checks.append(CheckResult('transaction_port_capacity', result.max_transaction_in_use <= result.config.transaction_capacity, f'Max simultaneous exchanges={result.max_transaction_in_use}, ports={result.config.transaction_capacity}.'))
    bad_capacity = []
    for name, row in result.type_results.items():
        if row['max_charging_in_use'] > row['charging_slots']:
            bad_capacity.append(f'{name}: max={row["max_charging_in_use"]}, slots={row["charging_slots"]}')
    checks.append(CheckResult('charging_capacity', not bad_capacity, 'No type exceeded its internal charging-slot capacity.' if not bad_capacity else '; '.join(bad_capacity)))
    bad_transactions = []
    for name, row in result.type_results.items():
        for duration in row['transaction_durations']:
            if not _close(duration, result.config.transaction_duration_minutes):
                bad_transactions.append(f'{name}: {duration}')
    checks.append(CheckResult('transaction_duration', not bad_transactions, 'All completed exchanges used the configured customer transaction time.' if not bad_transactions else 'Unexpected transaction durations: ' + ', '.join(bad_transactions)))
    bad_charging = []
    for name, row in result.type_results.items():
        for duration in row['completed_charging_durations']:
            if not _close(duration, row['ready_charge_minutes']):
                bad_charging.append(f'{name}: {duration} (expected {row["ready_charge_minutes"]})')
    checks.append(CheckResult('ready_charge_duration', not bad_charging, 'All completed charging jobs ended at the configured minimum ready charge level.' if not bad_charging else 'Unexpected charging durations: ' + ', '.join(bad_charging)))
    live_work = []
    for name, row in result.type_results.items():
        if row['live_reserved_at_end'] != 0:
            live_work.append(f'{name}.reserved={row["live_reserved_at_end"]}')
        if row['live_in_transaction_at_end'] != 0:
            live_work.append(f'{name}.in_transaction={row["live_in_transaction_at_end"]}')
        if row['live_charging_at_end'] != 0:
            live_work.append(f'{name}.charging={row["live_charging_at_end"]}')
    clock_ok = result.simulation_end_minute <= result.closing_minute + 1e-09
    checks.append(CheckResult('closing_cutoff', clock_ok and (not live_work), f'Simulation ended at t={result.simulation_end_minute:.6f} minutes (closing={result.closing_minute:.6f}). ' + ('No live work remains.' if not live_work else 'Live work at end: ' + ', '.join(live_work))))
    unmet_total = sum(row['lost'] for row in result.type_results.values())
    checks.append(CheckResult('unmet_demand_accounting', unmet_total == result.total_unmet_demand and unmet_total >= 0, f'Unmet demand total={unmet_total}.'))
    bad_lost = []
    for name, row in result.type_results.items():
        for event in row['lost_events']:
            if event['inventory_at_arrival'] != 0:
                bad_lost.append(f'{name} at t={event["time_minutes"]:.3f} (inventory={event["inventory_at_arrival"]})')
        if len(row['lost_events']) != row['lost']:
            bad_lost.append(f'{name}: unmet counter={row["lost"]}, events={len(row["lost_events"])}')
    checks.append(CheckResult('unmet_only_when_ready_stock_empty', not bad_lost, 'Every unmet request occurred with zero compatible ready batteries.' if not bad_lost else '; '.join(bad_lost)))
    config_types = set(result.config.battery_types.keys())
    result_types = set(result.type_results.keys())
    checks.append(CheckResult('battery_type_compatibility', config_types == result_types, f'Configured types={sorted(config_types)}, result types={sorted(result_types)}. Each type only serves and charges its own battery type.'))
    return checks


def all_passed(checks: List[CheckResult]) -> bool:
    return all(check.passed for check in checks)


def format_checks(checks: List[CheckResult]) -> str:
    return '\n'.join(f'[{"PASS" if check.passed else "FAIL"}] {check.name}: {check.detail}' for check in checks)


SUMMARY_COLUMNS = [
    'total_arrivals',
    'total_served',
    'total_lost',
    'service_level',
    'battery_availability_rate',
    'total_unmet_demand',
    'charging_capacity_utilization',
    'average_charging_queue_length',
    'currently_charging_at_end',
    'waiting_for_charging_at_end',
    'average_waiting_time_minutes',
    'transaction_utilization',
    'charging_utilization',
    'ending_charged_inventory',
    'ready_inventory_share',
    'storage_utilization',
    'empty_compartments',
    'unfinished_charging',
    'unfinished_reserved_swaps',
]


def summarize_replications(results: List[SimulationResult]) -> pd.DataFrame:
    frame = pd.DataFrame([result.to_flat_dict() for result in results])
    numeric = frame[SUMMARY_COLUMNS].apply(pd.to_numeric, errors='coerce')
    count = len(numeric)
    standard_deviation = numeric.std(ddof=1) if count > 1 else pd.Series(0.0, index=numeric.columns)
    return pd.DataFrame({
        'Metric': SUMMARY_COLUMNS,
        'Mean': [numeric[column].mean() for column in SUMMARY_COLUMNS],
        'SD': [standard_deviation[column] for column in SUMMARY_COLUMNS],
        '95% CI (+/-)': [1.96 * standard_deviation[column] / math.sqrt(count) for column in SUMMARY_COLUMNS],
    })


def summarize_scenarios(groups: Dict[str, List[SimulationResult]]) -> pd.DataFrame:
    rows = []
    for label, results in groups.items():
        frame = pd.DataFrame([result.to_flat_dict() for result in results])
        numeric = frame[SUMMARY_COLUMNS].apply(pd.to_numeric, errors='coerce')
        rows.append({
            'Scenario': label,
            'Replications': len(results),
            'Mean BAR (%)': numeric['battery_availability_rate'].mean(),
            'Mean unmet demand': numeric['total_unmet_demand'].mean(),
            'Mean CCU (%)': numeric['charging_capacity_utilization'].mean(),
            'Mean served': numeric['total_served'].mean(),
            'Mean lost': numeric['total_lost'].mean(),
            'Mean wait (min)': numeric['average_waiting_time_minutes'].mean(),
            'Mean charging queue': numeric['average_charging_queue_length'].mean(),
            'Mean ready stock share': numeric['ready_inventory_share'].mean(),
            'Mean exchange utilization': numeric['transaction_utilization'].mean(),
            'Mean ending inventory': numeric['ending_charged_inventory'].mean(),
        })
    return pd.DataFrame(rows)


def export_results_csv(results: List[SimulationResult], path: str) -> None:
    pd.DataFrame([result.to_flat_dict() for result in results]).to_csv(path, index=False)


def export_per_type_csv(result: SimulationResult, path: str) -> None:
    rows = []
    for name, row in result.type_results.items():
        rows.append({
            'Type': name,
            'Demand': row['arrivals'],
            'Successful swaps': row['served'],
            'Unmet requests': row['unmet_demand'],
            'BAR (%)': row['battery_availability_rate'],
            'CCU (%)': row['charging_capacity_utilization'],
            'Storage compartments': row['storage_capacity'],
            'Empty compartments': row['empty_compartments'],
            'Initial ready stock': row['initial_inventory'],
            'Final ready stock': row['ending_inventory'],
            'Charging slots': row['charging_slots'],
            'Currently charging': row['currently_charging_at_end'],
            'Waiting for charging': row['waiting_for_charging_at_end'],
            'Average charging queue': row['average_charging_queue_length'],
            'Minimum ready level': row['minimum_ready_charge_level'],
        })
    pd.DataFrame(rows).to_csv(path, index=False)
