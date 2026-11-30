"""Streamlit dashboard for the automated battery-swapping cabinet simulation.

Run with: streamlit run app.py

All simulation logic lives in ``simulation.py``. This file only builds widget
values, calls the engine, and presents results, replay, provenance, and checks.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from simulation import (
    BatteryTypeConfig,
    SimulationResult,
    StationConfig,
    all_passed,
    default_station_config,
    get_scenario,
    list_scenarios,
    run_replications,
    run_simulation,
    run_verification,
    scenario_parameter_records,
    summarize_replications,
    summarize_scenarios,
)

TYPE_COLORS = {'A': '#1f77b4', 'B': '#2ca02c', 'C': '#ff7f0e'}
DEFAULT_COLOR = '#7f7f7f'
UNFINISHED_COLOR = '#6a0dad'


def format_clock(minutes_from_opening: float, start_hour: float = 8.0) -> str:
    total = int(round(start_hour * 60 + minutes_from_opening)) % (24 * 60)
    hour, minute = divmod(total, 60)
    suffix = 'AM' if hour < 12 else 'PM'
    return f'{hour % 12 or 12}:{minute:02d} {suffix}'


def _ratio_pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return 'N/A'
    return f'{float(value) * 100:.1f}%'


def _pct(value: Any) -> str:
    if value is None or pd.isna(value):
        return 'N/A'
    return f'{float(value):.1f}%'


def _number(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return 'N/A'
    return f'{float(value):.{digits}f}'


def _type_names(type_count: int) -> List[str]:
    return [chr(ord('A') + index) for index in range(int(type_count))]


def _build_config(type_count: int, values: Dict[str, Any]) -> StationConfig:
    battery_types = {}
    for name in _type_names(type_count):
        battery_types[name] = BatteryTypeConfig(
            name=name,
            initial_inventory=int(values[f'cfg_{name}_inventory']),
            arrival_rate_per_hour=float(values[f'cfg_{name}_arrival']),
            charging_slots=int(values[f'cfg_{name}_slots']),
            charging_duration_hours=float(values[f'cfg_{name}_charge_hours']),
            storage_capacity=int(values[f'cfg_{name}_storage']),
            capacity_kwh=float(values[f'cfg_{name}_capacity_kwh']),
        )
    config = StationConfig(
        battery_types=battery_types,
        transaction_capacity=int(values['cfg_exchange_ports']),
        transaction_duration_minutes=float(values['cfg_transaction_minutes']),
        total_charging_slots=sum(item.charging_slots for item in battery_types.values()),
        minimum_ready_charge_level=float(values['cfg_min_ready_pct']) / 100.0,
        operating_start_hour=float(values['cfg_start_hour']),
        operating_duration_hours=float(values['cfg_duration_hours']),
    )
    config.validate()
    return config


def _config_signature(config: StationConfig) -> Tuple[Any, ...]:
    type_values = tuple(
        (
            name,
            item.initial_inventory,
            item.storage_capacity,
            item.arrival_rate_per_hour,
            item.charging_slots,
            item.charging_duration_hours,
            item.capacity_kwh,
        )
        for name, item in config.battery_types.items()
    )
    return (
        type_values,
        config.transaction_capacity,
        config.transaction_duration_minutes,
        config.minimum_ready_charge_level,
        config.total_charging_slots,
        config.operating_start_hour,
        config.operating_duration_hours,
    )


def _render_sidebar() -> None:
    defaults = default_station_config()
    with st.sidebar:
        st.header('Cabinet controls')
        st.selectbox(
            'Number of battery types',
            options=[1, 2, 3],
            index=2,
            key='cfg_type_count',
            help='Select how many compatible battery types the cabinet serves.',
        )
        st.number_input('Opening hour (0-23)', 0.0, 23.0, defaults.operating_start_hour, 0.5, key='cfg_start_hour')
        st.number_input('Operating duration (hours)', 0.5, 24.0, defaults.operating_duration_hours, 0.5, key='cfg_duration_hours')
        st.number_input('Customer exchange time (minutes)', 0.5, 60.0, defaults.transaction_duration_minutes, 0.5, key='cfg_transaction_minutes')
        st.number_input('Automated exchange ports', 1, 5, defaults.transaction_capacity, 1, key='cfg_exchange_ports')
        st.number_input(
            'Minimum ready charge level (%)',
            min_value=50,
            max_value=100,
            value=int(round(defaults.minimum_ready_charge_level * 100)),
            step=5,
            key='cfg_min_ready_pct',
            help='Returned batteries become ready-to-swap at this state of charge.',
        )
        st.caption('Storage compartments hold batteries; only the configured charging slots charge returned batteries.')
        for index, name in enumerate(_type_names(int(st.session_state['cfg_type_count']))):
            battery = defaults.battery_types.get(name)
            with st.expander(f'Type {name} parameters', expanded=index == 0):
                st.number_input('Initial ready inventory', 0, 500, battery.initial_inventory if battery else 10, 1, key=f'cfg_{name}_inventory')
                st.number_input('Storage compartments', 1, 500, battery.storage_capacity if battery else 15, 1, key=f'cfg_{name}_storage')
                st.number_input('Arrival rate (motorcycles/hour)', 0.0, 100.0, battery.arrival_rate_per_hour if battery else 1.0, 0.1, key=f'cfg_{name}_arrival')
                st.number_input('Active charging slots', 1, 20, battery.charging_slots if battery else 2, 1, key=f'cfg_{name}_slots')
                st.number_input('Full charge duration (hours)', 0.1, 24.0, battery.charging_duration_hours if battery else 2.0, 0.1, key=f'cfg_{name}_charge_hours')
                st.number_input('Battery capacity (kWh)', 0.1, 50.0, battery.capacity_kwh if battery else 1.0, 0.1, key=f'cfg_{name}_capacity_kwh')
        scenario_options = [scenario.key for scenario in list_scenarios()]
        scenario_labels = {scenario.key: f'{scenario.label} ({scenario.multiplier:g}x)' for scenario in list_scenarios()}
        st.selectbox('Demand scenario', scenario_options, scenario_options.index('normal'), format_func=lambda key: scenario_labels[key], key='cfg_scenario')
        st.number_input('Random seed', 0, 2_147_483_647, 2024, 1, key='cfg_seed')
        st.number_input('Replications for scenario comparison', 1, 100, 10, 1, key='cfg_replications')
        if st.button('Run again', width='stretch'):
            st.session_state.pop('run_key', None)
            st.rerun()
        st.divider()
        st.markdown('**Data status**')
        st.warning('Preliminary assumptions only. No verified Daet data is included.')


def compute_snapshot(result: SimulationResult, time_minutes: float) -> Dict[str, Any]:
    t = max(0.0, min(float(time_minutes), result.closing_minute))
    inventory = {name: row['initial_inventory'] for name, row in result.type_results.items()}
    customers: Dict[str, Dict[str, Any]] = {}
    charging: Dict[Tuple[str, int], Dict[str, Any]] = {}
    departure_times: Dict[str, float] = {}
    counters = {'arrivals': 0, 'served': 0, 'unmet': 0, 'charging_started': 0, 'charging_completed': 0}
    for event in result.events:
        if event['time'] > t + 1e-09:
            break
        event_type = event['event']
        customer_id = event.get('customer_id')
        battery_type = event.get('battery_type')
        if event_type == 'arrival':
            customers[customer_id] = {'id': customer_id, 'type': battery_type, 'arrival': event['time'], 'state': 'arrived', 'unfinished': False}
            counters['arrivals'] += 1
        elif event_type == 'battery_reserved':
            if battery_type in inventory:
                inventory[battery_type] -= 1
            if customer_id in customers:
                customers[customer_id]['state'] = 'awaiting_port'
        elif event_type == 'unmet_demand':
            counters['unmet'] += 1
            if customer_id in customers:
                customers[customer_id].update(state='unmet', unmet_time=event['time'])
        elif event_type == 'transaction_start':
            if customer_id in customers:
                customers[customer_id].update(state='in_port', transaction_start=event['time'])
        elif event_type == 'transaction_end':
            counters['served'] += 1
            departure_times[customer_id] = event['time']
            if customer_id in customers:
                customers[customer_id].update(state='served', transaction_end=event['time'])
        elif event_type == 'customer_unfinished':
            if customer_id in customers:
                customers[customer_id].update(state='unfinished_waiting', unfinished=True)
        elif event_type == 'transaction_interrupted':
            if customer_id in customers:
                customers[customer_id].update(state='unfinished_transaction', unfinished=True)
        elif event_type == 'charging_queued':
            if customer_id in customers and customers[customer_id]['state'] != 'served':
                customers[customer_id]['state'] = 'charging_queued'
        elif event_type == 'charging_start':
            slot = int(event['slot'])
            charging[battery_type, slot] = {'customer_id': customer_id, 'status': 'active'}
            counters['charging_started'] += 1
            if customer_id in customers:
                customers[customer_id]['state'] = 'charging'
        elif event_type == 'charging_end':
            slot = int(event['slot'])
            charging.pop((battery_type, slot), None)
            if battery_type in inventory:
                inventory[battery_type] += 1
            counters['charging_completed'] += 1
            if customer_id in customers:
                customers[customer_id]['state'] = 'charged'
        elif event_type in ('charging_interrupted', 'charging_unfinished_queued'):
            if event_type == 'charging_interrupted':
                slot = int(event['slot'])
                if (battery_type, slot) in charging:
                    charging[battery_type, slot]['status'] = 'unfinished'
            if customer_id in customers:
                customers[customer_id].update(state='charging_unfinished', unfinished=True)
    queue = sorted(
        (customer for customer in customers.values() if customer['state'] in ('awaiting_port', 'unfinished_waiting')),
        key=lambda customer: customer['arrival'],
    )
    ports = [customer for customer in customers.values() if customer['state'] in ('in_port', 'unfinished_transaction')]
    departing = [customers[customer_id] for customer_id, end in departure_times.items() if customer_id in customers and t - end <= 3.0]
    unmet_recent = [customer for customer in customers.values() if customer['state'] == 'unmet' and t - customer.get('unmet_time', t) <= 3.0]
    return {
        'time': t,
        'inventory': inventory,
        'customers': customers,
        'queue': queue,
        'ports': ports,
        'departing': departing,
        'unmet_recent': unmet_recent,
        'charging': charging,
        'counters': counters,
        'active_charging': sum(1 for item in charging.values() if item['status'] == 'active'),
    }


def timeseries(result: SimulationResult, step_minutes: int = 5) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for minute in range(0, int(result.closing_minute) + 1, max(1, int(step_minutes))):
        snapshot = compute_snapshot(result, minute)
        row: Dict[str, Any] = {
            'minute': minute,
            'clock': format_clock(minute, result.config.operating_start_hour),
            'arrivals': snapshot['counters']['arrivals'],
            'served': snapshot['counters']['served'],
            'unmet': snapshot['counters']['unmet'],
            'queue': len(snapshot['queue']),
            'charging': snapshot['active_charging'],
            'ready_stock': sum(snapshot['inventory'].values()),
        }
        for name, count in snapshot['inventory'].items():
            row[f'{name}_ready'] = count
        rows.append(row)
    return rows


def _bank_centers(names: List[str]) -> Dict[str, float]:
    if len(names) == 1:
        return {names[0]: 50.0}
    left, right = 22.0, 78.0
    step = (right - left) / (len(names) - 1)
    return {name: left + index * step for index, name in enumerate(names)}


def _slot_positions(center: float, slots: int) -> List[Tuple[float, float]]:
    return [(center + (index % 2 - 0.5) * 7.0, 82.0 - (index // 2) * 9.0) for index in range(slots)]


def _queue_positions(count: int) -> List[Tuple[float, float]]:
    return [(42.0 - index % 10 * 4.0, 14.0 - index // 10 * 6.0) for index in range(min(count, 20))]


def station_snapshot_figure(result: SimulationResult, time_minutes: float) -> go.Figure:
    snapshot = compute_snapshot(result, time_minutes)
    centers = _bank_centers(list(result.type_results.keys()))
    counters = snapshot['counters']
    fig = go.Figure()
    fig.add_shape(type='rect', x0=1, x1=99, y0=3, y1=20, fillcolor='#e8e8e8', line=dict(color='#999999', width=1), layer='below')
    fig.add_shape(type='line', x0=1, x1=99, y0=11, y1=11, line=dict(color='white', width=2, dash='dash'), layer='below')
    fig.add_shape(type='rect', x0=12, x1=88, y0=24, y1=98, fillcolor='#fbfbfb', line=dict(color='#777777', width=1.5), layer='below')
    fig.add_shape(type='rect', x0=42, x1=58, y0=48, y1=68, fillcolor='#fff2cc', line=dict(color='#bf9000', width=2), layer='below')
    for name, center in centers.items():
        color = TYPE_COLORS.get(name, DEFAULT_COLOR)
        fig.add_shape(type='rect', x0=center - 11, x1=center + 11, y0=70, y1=96, fillcolor=color, opacity=0.08, line=dict(color=color, width=1.5), layer='below')
        fig.add_annotation(x=center, y=97.5, text=f'TYPE {name}', showarrow=False, font=dict(size=11, color=color))
        fig.add_annotation(x=center, y=72, text=f'Ready: {snapshot["inventory"].get(name, 0)}', showarrow=False, font=dict(size=10, color='#333333'))
    fig.add_annotation(x=50, y=65, text=f'EXCHANGE PORTS ({result.config.transaction_capacity})', showarrow=False, font=dict(size=10, color='#7f6000'))
    fig.add_annotation(x=3, y=4, text='ARRIVALS / DEPARTURES', showarrow=False, font=dict(size=10, color='#555555'))
    positions = _queue_positions(len(snapshot['queue']))
    visible = snapshot['queue'][:len(positions)]
    fig.add_trace(
        go.Scatter(
            x=[p[0] for p in positions],
            y=[p[1] for p in positions],
            mode='markers+text',
            marker=dict(
                size=15,
                color=[TYPE_COLORS.get(c['type'], DEFAULT_COLOR) for c in visible],
                line=dict(color=[UNFINISHED_COLOR if c['unfinished'] else TYPE_COLORS.get(c['type'], DEFAULT_COLOR) for c in visible], width=2),
            ),
            text=[c['type'] for c in visible],
            textposition='middle center',
            textfont=dict(size=8, color='white'),
            customdata=[c['id'] for c in visible],
            hovertemplate='%{customdata} (queued for exchange)<extra></extra>',
            name='Queued for exchange',
        )
    )
    if snapshot['ports']:
        for index, customer in enumerate(snapshot['ports'][: result.config.transaction_capacity]):
            fig.add_trace(
                go.Scatter(
                    x=[46 + index * 4],
                    y=[58],
                    mode='markers+text',
                    marker=dict(
                        size=20,
                        color=TYPE_COLORS.get(customer['type'], DEFAULT_COLOR),
                        line=dict(color=UNFINISHED_COLOR if customer['unfinished'] else 'white', width=3),
                    ),
                    text=[customer['type']],
                    textposition='middle center',
                    textfont=dict(size=9, color='white'),
                    customdata=[customer['id']],
                    hovertemplate='%{customdata} (exchanging)<extra></extra>',
                    name='In exchange port',
                    showlegend=index == 0,
                )
            )
    if snapshot['departing']:
        departing = snapshot['departing'][:6]
        fig.add_trace(
            go.Scatter(
                x=[88 + index * 2 for index in range(len(departing))],
                y=[8] * len(departing),
                mode='markers',
                marker=dict(size=12, color=[TYPE_COLORS.get(c['type'], DEFAULT_COLOR) for c in departing], opacity=0.6),
                customdata=[c['id'] for c in departing],
                hovertemplate='%{customdata} (departed)<extra></extra>',
                name='Customer departed',
            )
        )
    empty_x: List[float] = []
    empty_y: List[float] = []
    active_x: List[float] = []
    active_y: List[float] = []
    active_colors: List[str] = []
    active_text: List[str] = []
    active_ids: List[str] = []
    unfinished_x: List[float] = []
    unfinished_y: List[float] = []
    unfinished_colors: List[str] = []
    unfinished_text: List[str] = []
    for name, row in result.type_results.items():
        for slot, (x, y) in enumerate(_slot_positions(centers[name], row['charging_slots'])):
            info = snapshot['charging'].get((name, slot))
            if info is None:
                empty_x.append(x)
                empty_y.append(y)
                continue
            target_x, target_y = (unfinished_x, unfinished_y) if info['status'] == 'unfinished' else (active_x, active_y)
            target_x.append(x)
            target_y.append(y)
            if info['status'] == 'unfinished':
                unfinished_colors.append(TYPE_COLORS.get(name, DEFAULT_COLOR))
                unfinished_text.append(f'{name}{slot + 1}')
            else:
                active_colors.append(TYPE_COLORS.get(name, DEFAULT_COLOR))
                active_text.append(f'{name}{slot + 1}')
                active_ids.append(info['customer_id'])
    fig.add_trace(go.Scatter(x=empty_x, y=empty_y, mode='markers', marker=dict(size=18, symbol='square-open', color='#bdbdbd'), hoverinfo='skip', name='Empty charging slot'))
    fig.add_trace(go.Scatter(x=active_x, y=active_y, mode='markers+text', marker=dict(size=20, symbol='square', color=active_colors), text=active_text, textposition='middle center', textfont=dict(size=8, color='white'), customdata=active_ids, hovertemplate='%{customdata} (charging internally)<extra></extra>', name='Charging battery'))
    fig.add_trace(go.Scatter(x=unfinished_x, y=unfinished_y, mode='markers+text', marker=dict(size=20, symbol='square', color=unfinished_colors, line=dict(color=UNFINISHED_COLOR, width=3)), text=unfinished_text, textposition='middle center', textfont=dict(size=8, color='white'), hovertemplate='Unfinished at closing<extra></extra>', name='Unfinished at closing'))
    title = (
        f'{format_clock(snapshot["time"], result.config.operating_start_hour)} | '
        f'arrivals {counters["arrivals"]} | served {counters["served"]} | unmet {counters["unmet"]} | '
        f'exchange queue {len(snapshot["queue"])} | charging {snapshot["active_charging"]}'
    )
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=13)),
        xaxis=dict(range=[0, 100], showgrid=False, showticklabels=False, fixedrange=True),
        yaxis=dict(range=[0, 100], showgrid=False, showticklabels=False, fixedrange=True),
        height=470,
        margin=dict(l=8, r=8, t=45, b=35),
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(orientation='h', yanchor='top', y=-0.04, xanchor='left', x=0, font=dict(size=9)),
        hovermode='closest',
    )
    return fig


def result_timeline_figure(rows: List[Dict[str, Any]], time_minutes: float) -> go.Figure:
    minutes = [row['minute'] for row in rows]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, subplot_titles=('Cumulative demand and service', 'Cabinet state'))
    for key, name, color in (('arrivals', 'Arrivals', '#555555'), ('served', 'Served', '#2ca02c'), ('unmet', 'Unmet', '#d62728')):
        figure.add_trace(go.Scatter(x=minutes, y=[row[key] for row in rows], name=name, mode='lines', line=dict(color=color, width=2)), row=1, col=1)
    for key, name, color in (('ready_stock', 'Ready stock', '#1f77b4'), ('queue', 'Exchange queue', '#ff7f0e'), ('charging', 'Charging', '#9467bd')):
        figure.add_trace(go.Scatter(x=minutes, y=[row[key] for row in rows], name=name, mode='lines', line=dict(color=color, width=2)), row=2, col=1)
    figure.add_vline(x=time_minutes, line=dict(color='#222222', width=1, dash='dot'), row=1, col=1)
    figure.add_vline(x=time_minutes, line=dict(color='#222222', width=1, dash='dot'), row=2, col=1)
    figure.update_xaxes(title_text='Minutes from opening', row=2, col=1)
    figure.update_yaxes(title_text='Customers', row=1, col=1)
    figure.update_yaxes(title_text='Count', row=2, col=1)
    figure.update_layout(height=470, margin=dict(l=8, r=8, t=45, b=35), paper_bgcolor='white', plot_bgcolor='white', legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1, font=dict(size=9)))
    return figure


def _headline_metrics(result: SimulationResult) -> None:
    first = st.columns(4)
    first[0].metric('Arrivals', result.total_arrivals)
    first[1].metric('Successful swaps', result.total_served)
    first[2].metric('Unmet demand', result.total_unmet_demand)
    first[3].metric('Service level', _ratio_pct(result.service_level))
    second = st.columns(4)
    second[0].metric('BAR', _pct(result.battery_availability_rate))
    second[1].metric('CCU', _pct(result.charging_capacity_utilization))
    second[2].metric('Avg charging queue', _number(result.average_charging_queue_length))
    second[3].metric('Avg exchange queue wait', f'{_number(result.average_waiting_time_minutes)} min')
    third = st.columns(4)
    third[0].metric('Exchange port utilization', _ratio_pct(result.transaction_utilization))
    third[1].metric('Charging utilization', _ratio_pct(result.charging_utilization))
    third[2].metric('Ready stock at close', result.ending_charged_inventory)
    third[3].metric('Charging completed', sum(row['charging_completed'] for row in result.type_results.values()))
    fourth = st.columns(4)
    fourth[0].metric('Charging at close', result.currently_charging_at_end)
    fourth[1].metric('Waiting for charging at close', result.waiting_for_charging_at_end)
    fourth[2].metric('Unfinished exchanges', result.unfinished_transactions_in_progress)
    fourth[3].metric('Unfinished charging', result.unfinished_charging)
    fifth = st.columns(4)
    fifth[0].metric('Ready stock share', _ratio_pct(result.ready_inventory_share))
    fifth[1].metric('Storage utilization', _ratio_pct(result.storage_utilization))
    fifth[2].metric('Empty compartments', result.empty_compartments)
    fifth[3].metric('Minimum ready level', _pct(result.config.minimum_ready_charge_level * 100))


def _per_type_frame(result: SimulationResult) -> pd.DataFrame:
    rows = []
    for name, row in result.type_results.items():
        share = row['ending_inventory'] / row['initial_inventory'] if row['initial_inventory'] else 0.0
        rows.append(
            {
                'Type': name,
                'Storage compartments': row['storage_capacity'],
                'Empty compartments': row['empty_compartments'],
                'Capacity (kWh)': row['capacity_kwh'],
                'Initial ready stock': row['initial_inventory'],
                'Demand': row['arrivals'],
                'Successful swaps': row['served'],
                'Unmet': row['unmet_demand'],
                'BAR (%)': row['battery_availability_rate'],
                'Final ready stock': row['ending_inventory'],
                'Ready share (%)': share * 100.0,
                'Charging slots': row['charging_slots'],
                'Ready after (min)': row['ready_charge_minutes'],
                'Charging at close': row['currently_charging_at_end'],
                'Waiting for charging': row['waiting_for_charging_at_end'],
                'Avg charging queue': row['average_charging_queue_length'],
                'Avg exchange wait (min)': row['average_waiting_time_minutes'],
                'CCU (%)': row['charging_capacity_utilization'],
            }
        )
    return pd.DataFrame(rows)


def _render_results(result: SimulationResult, config: StationConfig) -> None:
    st.subheader('Replication results')
    st.caption('Customers leave after the exchange transaction; returned batteries charge inside the cabinet. These are preliminary results from assumed inputs, not empirical findings from Daet.')
    _headline_metrics(result)
    st.divider()
    st.subheader('Summary across one replication')
    st.dataframe(summarize_replications([result]), width='stretch', hide_index=True)
    st.subheader('Results by battery type')
    per_type = _per_type_frame(result)
    st.dataframe(per_type, width='stretch', hide_index=True)
    left, right = st.columns(2)
    with left:
        figure = px.bar(per_type, x='Type', y='BAR (%)', color='Type', color_discrete_map=TYPE_COLORS, title='Battery availability rate by type')
        figure.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figure, width='stretch')
    with right:
        figure = px.bar(per_type, x='Type', y='CCU (%)', color='Type', color_discrete_map=TYPE_COLORS, title='Charging capacity utilization by type')
        figure.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figure, width='stretch')
    left, right = st.columns(2)
    with left:
        figure = px.bar(per_type, x='Type', y='Unmet', color='Type', color_discrete_map=TYPE_COLORS, title='Unmet demand by type')
        figure.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figure, width='stretch')
    with right:
        figure = px.bar(per_type, x='Type', y='Final ready stock', color='Type', color_discrete_map=TYPE_COLORS, title='Ready-to-swap stock at close by type')
        figure.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figure, width='stretch')
    st.divider()
    download_left, download_right = st.columns(2)
    with download_left:
        st.download_button('Download replication result CSV', data=pd.DataFrame([result.to_flat_dict()]).to_csv(index=False), file_name='replication_result.csv', mime='text/csv', width='stretch')
    with download_right:
        st.download_button('Download per-type result CSV', data=per_type.to_csv(index=False), file_name='per_type_results.csv', mime='text/csv', width='stretch')
    st.divider()
    st.subheader('Scenario comparison')
    st.caption('Low/normal/high are the primary scenarios; peak is a stress case. This directly tests the research question: how inventory and charging capacity affect BAR, successful swaps, and unmet demand.')
    if st.button('Run scenario comparison'):
        groups = {}
        replications = int(st.session_state['cfg_replications'])
        scenarios = [get_scenario(key) for key in ('low', 'normal', 'high', 'peak')]
        with st.spinner(f'Running {replications * len(scenarios)} replications...'):
            for scenario in scenarios:
                groups[scenario.label] = run_replications(
                    config=config,
                    scenario=scenario,
                    replications=replications,
                    base_seed=int(st.session_state['cfg_seed']),
                    record_events=False,
                )
        st.session_state['scenario_comparison'] = summarize_scenarios(groups)
    if 'scenario_comparison' in st.session_state:
        comparison = st.session_state['scenario_comparison']
        st.dataframe(comparison, width='stretch', hide_index=True)
        figure = px.bar(comparison, x='Scenario', y='Mean BAR (%)', title='Mean battery availability rate by scenario')
        figure.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figure, width='stretch')
        st.download_button('Download scenario comparison CSV', data=comparison.to_csv(index=False), file_name='scenario_comparison.csv', mime='text/csv')


def _toggle_play() -> None:
    st.session_state['playing'] = not bool(st.session_state.get('playing', False))


def _render_simulation(result: SimulationResult, rows: List[Dict[str, Any]]) -> None:
    st.subheader('2D cabinet replay')
    st.caption('Replay one SimPy replication. Customers exchange a battery at an automated port and leave; returned batteries then queue for internal charging slots.')
    closing = int(result.closing_minute)
    st.session_state.setdefault('time_minutes', 0)
    st.session_state.setdefault('playing', False)
    if bool(st.session_state['playing']):
        current = int(st.session_state['time_minutes'])
        if current >= closing:
            st.session_state['playing'] = False
            st.session_state['time_minutes'] = 0
        else:
            st.session_state['time_minutes'] = current + 1
            time.sleep(0.03)
            st.rerun()
    controls = st.columns([1, 1, 2])
    controls[0].button('Pause' if st.session_state['playing'] else 'Play', on_click=_toggle_play, width='stretch')
    if controls[1].button('Reset', width='stretch'):
        st.session_state['playing'] = False
        st.session_state['time_minutes'] = 0
        st.rerun()
    time_minutes = st.slider('Simulation time (minutes from opening)', 0, closing, step=1, key='time_minutes')
    controls[2].caption(f'Clock: {format_clock(time_minutes, result.config.operating_start_hour)}')
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(station_snapshot_figure(result, time_minutes), width='stretch')
    with right:
        st.plotly_chart(result_timeline_figure(rows, time_minutes), width='stretch')
    snapshot = compute_snapshot(result, time_minutes)
    metrics = st.columns(6)
    metrics[0].metric('Arrivals so far', snapshot['counters']['arrivals'])
    metrics[1].metric('Swaps so far', snapshot['counters']['served'])
    metrics[2].metric('Unmet so far', snapshot['counters']['unmet'])
    metrics[3].metric('Exchange queue', len(snapshot['queue']))
    metrics[4].metric('Charging now', snapshot['active_charging'])
    metrics[5].metric('Ready stock now', sum(snapshot['inventory'].values()))
    with st.expander('Events within 10 minutes of the selected time'):
        window = [event for event in result.events if abs(event['time'] - float(time_minutes)) <= 10.0]
        if window:
            st.dataframe(pd.DataFrame(window), width='stretch', hide_index=True)
        else:
            st.caption('No events within 10 minutes of the selected time.')


def _render_parameters(config: StationConfig) -> None:
    st.subheader('Parameters and data sources')
    st.warning('Every value below is a preliminary testing assumption. None are observed or verified operational data from Daet.')
    parameter_rows = [
        {
            'Parameter': record.parameter,
            'Battery type': record.battery_type,
            'Value': record.value,
            'Unit': record.unit,
            'Classification': record.classification,
            'Source': record.source,
            'Notes': record.notes,
        }
        for record in config.to_parameter_records() + scenario_parameter_records()
    ]
    st.dataframe(pd.DataFrame(parameter_rows), width='stretch', hide_index=True)
    st.download_button('Download parameter settings CSV', data=pd.DataFrame(parameter_rows).to_csv(index=False), file_name='parameter_settings.csv', mime='text/csv')


def _render_validation(result: SimulationResult) -> None:
    st.subheader('Verification checks')
    st.caption('These checks verify that the code matches the cabinet model specification. They do not establish empirical validity against real station data.')
    checks = run_verification(result)
    check_frame = pd.DataFrame([{'Check': check.name, 'Status': 'PASS' if check.passed else 'FAIL', 'Detail': check.detail} for check in checks])
    st.dataframe(check_frame, width='stretch', hide_index=True)
    if all_passed(checks):
        st.success('All verification checks passed for this replication.')
    else:
        st.error('One or more verification checks failed. See the table above.')
    st.subheader('Model identities')
    st.markdown(
        'For battery type `i`: `Ii(t) = Ii(0) - Si(t) + Ri(t)`, with `Ii(t) >= 0` and '
        '`0 <= Bci(t) <= Ci`. A returned battery re-enters ready inventory only when it '
        'reaches the configured minimum ready charge level. Performance indicators are '
        '`BAR = Si / Di x 100`, `U = sum Ui`, and '
        '`CCU = occupied charging time / (Ci x H) x 100`.'
    )
    st.info(
        'This is an automated cabinet, not a parking-and-charge station. The customer '
        'exchanges a depleted battery for a compatible ready battery at an exchange port '
        'and leaves; the returned battery is managed by the internal BMS without customer '
        'waiting for recharge. Storage compartments are separate from active charging slots.'
    )
    st.subheader('Closing cutoff policy')
    st.markdown(
        'The cabinet operates on the half-open interval `[0, closing)`: arrivals at or after '
        'closing are not admitted; exchange transactions and internal charging jobs must '
        'finish before closing; unfinished work is interrupted and reported separately.'
    )
    st.info('Empirical validation is intentionally not claimed. The project does not yet contain verified operational data from Daet.')


def main() -> None:
    st.set_page_config(page_title='Automated Battery-Swapping Cabinet Simulator', layout='wide', initial_sidebar_state='expanded')
    st.title('Automated Battery-Swapping Cabinet — 2D Simulator')
    st.caption('Discrete-event simulation of ready-to-swap inventory, internal charging capacity, successful swaps, and unmet demand under low, normal, and high demand. All current inputs are preliminary assumptions.')
    _render_sidebar()
    try:
        config = _build_config(int(st.session_state['cfg_type_count']), st.session_state)
    except ValueError as exc:
        st.error(f'Invalid configuration: {exc}')
        st.stop()
    scenario = get_scenario(str(st.session_state['cfg_scenario']))
    seed = int(st.session_state['cfg_seed'])
    run_key = (_config_signature(config), scenario.key, seed)
    if st.session_state.get('run_key') != run_key or 'sim_result' not in st.session_state:
        st.session_state.pop('scenario_comparison', None)
        st.session_state.pop('sim_rows', None)
        with st.spinner('Running the discrete-event simulation...'):
            st.session_state['sim_result'] = run_simulation(config=config, scenario=scenario, seed=seed, record_events=True)
        st.session_state['sim_rows'] = timeseries(st.session_state['sim_result'], step_minutes=5)
        st.session_state['time_minutes'] = 0
        st.session_state['playing'] = False
        st.session_state['run_key'] = run_key
    result: SimulationResult = st.session_state['sim_result']
    rows: List[Dict[str, Any]] = st.session_state['sim_rows']
    tab_results, tab_simulation, tab_parameters, tab_validation = st.tabs(['Results', '2D Simulation', 'Parameters', 'Validation'])
    with tab_results:
        _render_results(result, config)
    with tab_simulation:
        _render_simulation(result, rows)
    with tab_parameters:
        _render_parameters(config)
    with tab_validation:
        _render_validation(result)


if __name__ == '__main__':
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        print('Run this app with: streamlit run app.py')
    else:
        main()
