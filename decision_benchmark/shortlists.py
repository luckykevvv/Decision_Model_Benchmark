"""Count CLINC150 routing outcomes before and after changing the shortlist."""
import numpy as np

from systematic.analyze import select_threshold


def routing_counts(data):
    oos = np.asarray(data['oos'], dtype=bool)
    calibration = np.arange(len(oos)) < data['n_cal']
    test = ~calibration
    menus = data['menus']
    common = test & np.asarray(menus['k2']['hit'], dtype=bool)
    base = {}
    rows = []
    for name in sorted(menus, key=lambda key: key != 'k2'):
        menu = menus[name]
        hit = np.asarray(menu['hit'], dtype=bool)
        covered = test & hit
        missed = test & ~hit & ~oos
        outside = test & oos
        cal_hit = calibration & hit

        def counts(reject, correct):
            return dict(condition=name, covered_n=covered.sum(), miss_n=missed.sum(),
                        oos_n=outside.sum(), covered_rejected=(covered & reject).sum(),
                        miss_rejected=(missed & reject).sum(), oos_rejected=(outside & reject).sum(),
                        correct=(covered & correct).sum(), common_correct=(common & correct).sum(),
                        new_correct=(covered & ~common & correct).sum())

        rows.append(dict(readout='native', policy='native', tau=None, cal_covered=cal_hit.sum(),
                         cal_ones=None, **counts(np.asarray(menu['native_reject'], dtype=bool),
                                                 np.asarray(menu['native_correct'], dtype=bool))))
        ordinary = np.asarray(menu['ordinary'], dtype=bool)
        for tag, values in menu['scores'].items():
            scores = np.asarray(values)
            local = select_threshold(scores[cal_hit], scores[calibration & ~hit])
            if name == 'k2':
                base[tag] = local
            ones = None if tag.endswith('logodds') else (scores[cal_hit] == 1).sum()
            for policy, threshold in [('reuse', base[tag]), ('local', local)]:
                reject = scores > threshold
                rows.append(dict(readout=tag, policy=policy, tau=threshold,
                                 cal_covered=cal_hit.sum(), cal_ones=ones,
                                 **counts(reject, ordinary & ~reject)))
    return rows
