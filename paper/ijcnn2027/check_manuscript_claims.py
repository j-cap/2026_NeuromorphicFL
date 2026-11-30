"""Check the current calibrated-panel narrative against regenerated evidence.

Historical evidence remains independently checked by its original builders.
Current headline: the closed CIFAR and Fashion-MNIST three-architecture panel.
"""
from pathlib import Path
import csv

PAPER = Path(__file__).resolve().parent


def read(name):
    with (PAPER / 'evidence' / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    source = ' '.join((PAPER / 'main.tex').read_text(encoding='utf-8').split())
    supplement = ' '.join((PAPER / 'supplement.tex').read_text(encoding='utf-8').split())
    supporting_source = ' '.join((source, supplement,
        ' '.join((PAPER/'supplementary/extended_analysis.tex').read_text().split()),
        ' '.join((PAPER/'supplementary/alignment_audit.tex').read_text().split())))
    endpoints = read('calibrated_core_endpoints.csv')
    targets = read('calibrated_core_targets.csv')
    effects = read('calibrated_core_endpoint_effects.csv')
    for panel in ('compact_cnn', 'resnet14'):
        event = next(x for x in endpoints if x['panel'] == panel and x['method'] == 'event')
        others = [x for x in endpoints if x['panel'] == panel and x['method'] != 'event']
        assert all(float(event['unicast_total_bits_mean']) < float(x['unicast_total_bits_mean']) for x in others)
        for row in targets:
            if row['panel'] != panel:
                continue
            assert float(row['ratio_ci95_high']) < 1
            assert int(row['event_reached']) == 10
            assert int(row['common_hits']) == (9 if panel == 'compact_cnn' and row['reference'] == 'dense' and float(row['target_percent']) == 55 else 10)
        for method in ('stc', 'ef_topk', 'strom', 'dense'):
            row = next(x for x in targets if x['panel'] == panel and x['reference'] == method and float(x['target_percent']) == 50)
            assert int(row['cost_wins']) == 10
            value = f"{float(row['saving_percent']):.1f}"
            assert value + r'\%' in source, ('missing 50% cost saving', panel, method, value)
    for method in ('event', 'strom', 'stc', 'ef_topk'):
        row = next(x for x in endpoints if x['panel'] == 'resnet14' and x['method'] == method)
        value = f"${100*float(row['final_test_accuracy_mean']):.2f}\\pm{100*float(row['final_test_accuracy_std']):.2f}\\%$"
        assert value in source, ('missing ResNet predictive endpoint', method, value)
        cost = f"{float(row['unicast_total_bits_mean'])/1e9:.3f}"
        assert cost + '~Gbit' in source, ('missing endpoint cost', method, cost)
    for method in ('stc', 'ef_topk'):
        row = next(x for x in effects if x['panel'] == 'resnet14' and x['reference'] == method and x['metric'] == 'accuracy_difference_pp')
        for field in ('estimate', 'ci95_low', 'ci95_high'):
            assert f"{float(row[field]):.2f}" in source
    required = (
        '14,400 unique training rounds', 'Historical budgets and selection rules',
        '95\\% Student-$t$ intervals on the log scale',
        'does not establish equivalence or noninferiority',
        'not a new untouched dataset', 'sparse STC development point',
        '128-bit header', 'U_R\\leq135P_R', 'byte-equivalent',
        'The STC interval', 'Broader datasets and model families remain',
        'without interpolation', 'not compute-matched',
    )
    for fragment in required:
        assert fragment in source, ('missing claim qualification', fragment)
    mlp_endpoints = [r for r in read('three_architecture_endpoints.csv') if r['panel'] == 'fmnist_mlp']
    mlp_targets = [r for r in read('three_architecture_targets.csv') if r['panel'] == 'fmnist_mlp']
    mlp_effects = [r for r in read('three_architecture_endpoint_effects.csv') if r['panel'] == 'fmnist_mlp']
    coverage = [r for r in read('three_architecture_coverage.csv') if r['panel'] == 'fmnist_mlp']
    event = next(r for r in mlp_endpoints if r['method'] == 'event')
    for row in mlp_endpoints:
        assert int(row['n']) == 10 and int(row['rounds']) == 1500
        if row['method'] != 'event':
            assert float(event['unicast_total_bits_mean']) < float(row['unicast_total_bits_mean'])
    for row in mlp_effects:
        if row['metric'] == 'unicast_ratio':
            assert int(row['paired_cost_wins']) == 10 and float(row['ci95_high']) < 1
        if row['metric'] == 'accuracy_difference_pp':
            assert float(row['ci95_low']) < 0 < float(row['ci95_high'])
    for method in ('event', 'stc', 'strom'):
        row = next(r for r in mlp_endpoints if r['method'] == method)
        endpoint = "$"+f"{100*float(row['final_test_accuracy_mean']):.2f}\\pm{100*float(row['final_test_accuracy_std']):.2f}\\%$"
        assert endpoint in source, ('missing MLP endpoint', method, endpoint)
        assert f"{float(row['unicast_total_bits_mean'])/1e9:.3f}~Gbit" in source
    for row in mlp_targets:
        if int(row['target_percent']) in (80, 85):
            assert int(row['common_hits']) == 10
    strom85 = next(r for r in mlp_targets if r['reference'] == 'strom' and int(r['target_percent']) == 85)
    stc85 = next(r for r in mlp_targets if r['reference'] == 'stc' and int(r['target_percent']) == 85)
    assert float(strom85['ratio_ci95_low']) > 1 and int(strom85['later']) == 9
    assert float(stc85['ratio_ci95_high']) < 1 and int(stc85['cost_wins']) == 10
    for method, hits, common in (('strom', 8, 7), ('stc', 9, 9), ('ef_topk', 7, 6), ('dense', 9, 8)):
        r = next(r for r in coverage if r['method'] == method and int(r['target_percent']) == 87)
        p = next(r for r in mlp_targets if r['reference'] == method and int(r['target_percent']) == 87)
        assert int(r['reached']) == hits and int(p['common_hits']) == common
    for fragment in (
        'three architectures on two datasets', '150 method--seed outcomes',
        '12,000 per MLP family', '54,000/6,000', 'full reset',
        '17.6\\% [11.9,22.8]', '10.0\\% [0.7,20.3] more traffic',
        '37.6\\% [37.2,37.9]', '14.5\\% [14.2,14.8]',
        'All four MLP paired accuracy intervals span zero',
        'Only three Event runs finish at or above 87\\%',
        'common hits are 7/9/6/8', 'gain three', '1,500 rounds',
    ):
        assert fragment in source, ('missing MLP qualification', fragment)
    assert 'figures/three_architecture_trajectories.pdf' in source
    assert 'figures/event_fedavg_overview.pdf' in source
    assert 'figures/three_architecture_protocol.pdf' not in source
    assert 'figures/three_architecture_target_ratios.pdf' in source
    assert 'generated/three_architecture_results' in source
    assert 'generated/review_m1_m3_targets' in source
    for stale in ('STC is not numerically evaluated', '38.66', '3,000 rounds', 'principal four-benchmark', 'nondominated among the tested mean'):
        assert stale not in source, ('stale headline', stale)
    # The separate calibrated extension replaces historical P20 in the prose.
    part = read('calibrated_participation_endpoints.csv')
    part_effects = read('calibrated_participation_endpoint_effects.csv')
    part_targets = read('calibrated_participation_targets.csv')
    part_coverage = read('calibrated_participation_coverage.csv')
    part_table = (PAPER/'generated/calibrated_participation_results.tex').read_text()
    assert len(part) == 15 and len(part_effects) == 72 and len(part_targets) == 36
    for active in (50, 10, 5):
        rows = [r for r in part if int(r['active_clients']) == active]
        event = next(r for r in rows if r['method'] == 'event')
        assert all(int(r['n']) == 10 and int(r['rounds']) == 1800 for r in rows)
        assert all(float(event['unicast_total_bits_mean']) < float(r['unicast_total_bits_mean'])
                   and float(event['final_test_accuracy_mean']) > float(r['final_test_accuracy_mean'])
                   for r in rows if r['method'] != 'event')
        for row in part_effects:
            if int(row['active_clients']) != active:
                continue
            if row['metric'] in ('unicast_ratio', 'operational_ratio'):
                assert int(row['event_fewer_bits']) == 10 and float(row['ci95_high']) < 1
            if active != 50 and row['reference'] != 'dense' and row['metric'] == 'accuracy_difference_pp':
                assert float(row['ci95_low']) < 0 < float(row['ci95_high'])
        for row in part_coverage:
            if int(row['active_clients']) == active and float(row['target_accuracy']) in (.45, .50):
                assert int(row['reached']) == 10
        if active != 50:
            endpoint = f"{100*float(event['final_test_accuracy_mean']):.2f}\\pm{100*float(event['final_test_accuracy_std']):.2f}"
            assert endpoint in part_table, ('participation accuracy', endpoint)
            assert f"{float(event['unicast_total_bits_mean'])/1e9:.3f}" in part_table
            for method in ('stc', 'strom'):
                row = next(r for r in part_effects if int(r['active_clients']) == active
                           and r['reference'] == method and r['metric'] == 'unicast_ratio')
                phrase = f"{float(row['saving_percent']):.1f}\\% [{float(row['saving_ci95_low']):.1f},{float(row['saving_ci95_high']):.1f}]"
                assert phrase in source, ('participation saving', active, method, phrase)
    p50 = next(r for r in part_targets if int(r['active_clients']) == 10
               and r['reference'] == 'stc' and float(r['target_accuracy']) == .5)
    assert int(p50['common_hits']) == 10 and float(p50['ci95_low']) < 1 < float(p50['ci95_high'])
    unresolved = [r for r in part_targets if r['estimate'] and float(r['ci95_low']) < 1 < float(r['ci95_high'])]
    assert {(int(r['active_clients']), r['reference'], float(r['target_accuracy'])) for r in unresolved} == {
        (10, 'stc', .50), (10, 'strom', .45)}
    for method, count in (('event', 9), ('strom', 10), ('stc', 7), ('ef_topk', 8), ('dense', 0)):
        row = next(r for r in part_coverage if int(r['active_clients']) == 5
                   and r['method'] == method and float(r['target_accuracy']) == .55)
        assert int(row['reached']) == count
    for method, count in (('strom', 9), ('stc', 6), ('ef_topk', 7)):
        row = next(r for r in part_targets if int(r['active_clients']) == 5
                   and r['reference'] == method and float(r['target_accuracy']) == .55)
        assert int(row['common_hits']) == count
    for fragment in ('transfers all five calibrated settings unchanged', 'All 150 fits start fresh',
                     '450,000, 90,000 and 45,000', 'hypothetical final synchronization',
                     'participation-specific retuning', 'smaller exact dense checkpoint',
                     'partial-participation accuracy intervals', 'Operational traffic excludes only',
                     '75.8\\% and 84.9\\%', '16.6\\% with interval [$-5.0,33.8$]',
                     '26.2\\% [17.8,33.7]', '9, 10, 7, 8 and 0 runs', 'common-hit denominators'):
        assert fragment in source, ('participation qualification', fragment)
    assert 'figures/calibrated_participation_trajectories.pdf' in source
    assert 'generated/calibrated_participation_results' in source
    for stale in ('figures/p20_participation_accuracy.pdf', 'The new five-method ranking is untested here',
                  '$56.44\\pm0.61\\%$', '$55.39\\pm0.80\\%$'):
        assert stale not in source, ('historical participation narrative', stale)
    # Preserve the reviewed finite-trajectory/conditional-expectation boundary.
    for fragment in ('This normalized trajectory ratio compares realized first-order descent',
                     'not the theoretical', '11.64', '[-12.79,-10.49]', '[-0.01,0.85]',
                     'cannot establish the conditional expectation', '29.4\\%'):
        assert fragment in supporting_source, ('mechanism/theory qualification drift', fragment)
    # M1 adds exploratory targets, preserving the original declared panels.
    late = read('review_m1_m3_late_targets.csv')
    late_coverage = read('review_m1_m3_late_coverage.csv')
    assert len(late) == 12 and len(late_coverage) == 15
    target_tex = (PAPER/'generated/review_m1_m3_targets.tex').read_text()
    for level in (70, 72, 75):
        r = next(x for x in late if x['reference'] == 'stc' and float(x['target_percent']) == level)
        assert r['analysis'] == 'exploratory_post_hoc'
        assert int(r['common_hits']) == (8 if level == 75 else 10)
        assert int(r['event_reached']) == (8 if level == 75 else 10)
        assert int(r['reference_reached']) == 10
        assert float(r['ratio_ci95_low']) < 1 < float(r['ratio_ci95_high'])
        value = f"{float(r['saving_percent']):.1f} [{float(r['saving_ci95_low']):.1f}, {float(r['saving_ci95_high']):.1f}]"
        assert value in target_tex, ('late-target table', level, value)
    for method, hits in (('event', 8), ('stc', 10), ('ef_topk', 10), ('strom', 0), ('dense', 0)):
        r = next(x for x in late_coverage if x['method'] == method and float(x['target_percent']) == 75)
        assert int(r['reached']) == hits
    ef = next(x for x in late if x['reference'] == 'ef_topk' and float(x['target_percent']) == 75)
    assert int(ef['common_hits']) == 8 and float(ef['ratio_ci95_high']) < 1
    assert f"{float(ef['saving_percent']):.1f}\\% [{float(ef['saving_ci95_low']):.1f},{float(ef['saving_ci95_high']):.1f}]" in source
    # M3 makes the supporting-study settings and experimental unit explicit.
    protocols = read('review_m1_m3_audit_protocols.csv')
    assert len(protocols) == 7
    for row in protocols:
        if row['study'] == 'alignment':
            assert int(row['rounds']) == 150 and float(row['init_scale']) == .5
            assert int(row['reference_images_per_client']) == 6000
        else:
            assert int(row['rounds']) == 120 and float(row['init_scale']) == 1
            assert float(row['threshold']) == (.01 if row['variant'] == 'memoryless_full' else .025)
    for fragment in ('post-hoc checks of the same frozen histories', 'target attainment is 8/10 versus 10/10',
                     'All twelve exploratory contrasts', 'eight common-hit pairs',
                     '150 rounds with', 'initialization scale is 0.5', '6,000 training images per client',
                     'minimum absolute log-traffic distance', 'training CE as tie breaker',
                     'memoryless threshold is 0.01', 'seed-level summaries',
                     'calibrated, matched-traffic operating point'):
        assert fragment in supporting_source, ('M1/M3 qualification', fragment)
    assert 'generated/review_m1_m3_alignment_table' in supplement
    assert 'generated/review_m1_m3_alignment_table' not in source
    assert 'generated/review_m1_m3_operator_table' in source
    assert 'generated/p11_alignment_table' not in source
    assert 'generated/p15_operator_ablation_table' not in source
    assert '31 independently audited checkpoints' not in source
    print('Validated 72 predeclared and 12 exploratory target contrasts, predictive/coverage exceptions, supporting-audit protocols and seed-level units')


if __name__ == '__main__':
    main()
