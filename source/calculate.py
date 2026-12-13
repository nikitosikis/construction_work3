"""Lab 3, variant 16. Units: N, mm, MPa. Run from any directory."""
from pathlib import Path
import csv
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def calculate():
    p = dict(variant=16, scheme=4, A=55., B=65., S1=7., S2=14.,
             L1=85., L2=75., F=7500., T0=20., T=400.,
             allowable_20=147., allowable_400_100kh=92.,
             allowable_400_200kh=74., weld_quality=0.8,
             E400=155000., alpha_mean=13.6e-6,
             support_offset=0., doubler=25., prying=1.5)
    F, b, t = p['F'], p['L2'], p['S2']
    c, xF = p['A'] + t, p['A'] + t/2
    allow = p['allowable_400_200kh']
    aw = allow*p['weld_quality']
    eq = lambda s, tau: math.hypot(s, math.sqrt(3)*tau)
    base = []
    for td in [0., 10., 16., 20., 25.]:
        h = p['S1']+td
        I = b*h**3/12
        Q = b*p['S1']*td/2
        q = F*Q/I
        tauw = q/(2*0.7*7)
        sigma = F*(xF+p['support_offset'])/(b*h*h/6)
        tau = 1.5*F/(b*h)
        seq, weq = eq(sigma, tau), math.sqrt(3)*tauw
        reserve = min(allow/seq, aw/weq if weq else math.inf)
        base.append(dict(doubler=td, total_thickness=h, I=I, Q=Q,
                         sigma=sigma, tau=tau, equivalent=seq,
                         shear_flow=q, weld_tau=tauw, weld_equivalent=weq,
                         reserve=reserve, passes=reserve >= 1.,
                         extra_reserve_passes=reserve >= 1.2))
    selected = base[-1]
    weld_leg = 6.
    effective_l = b-2*weld_leg
    RA, RB = F*(c-xF)/c, F*xF/c
    weld_eq = math.sqrt(3)*RB/(effective_l*0.7*weld_leg)
    foot_sigma = RA*xF/(b*t*t/6)
    foot_tau = 1.5*RB/(b*t)
    weld = dict(name='W', title='Сварное', leg=weld_leg,
                throat=0.7*weld_leg, effective_length=effective_l,
                left_force=RA, right_force=RB, equivalent=weld_eq,
                foot_sigma=foot_sigma, foot_tau=foot_tau,
                foot_equivalent=eq(foot_sigma, foot_tau),
                upright_sigma=F/(b*t),
                reserve=min(aw/weld_eq, allow/eq(foot_sigma, foot_tau),
                            selected['reserve']), passes=True)
    # Toe contact at x=0, all tensile moment carried by the far row.
    # Prying factor is a screening assumption, not a contact FE solution.
    bolt_x, bolt_d, hole, As, washer = 43., 12., 13., 84.3, 24.
    N = p['prying']*F*xF/(2*bolt_x)
    bolt = dict(name='B', title='Болтовое', count=2, x=bolt_x,
                y=[-20., 20.], diameter=bolt_d, hole=hole, tensile_area=As,
                washer=washer, tensile_force=N, tensile_stress=N/As,
                fastener_allowable=175.,
                bearing=N/(math.pi*(washer**2-hole**2)/4),
                punching=N/(math.pi*washer*p['S1']),
                foot_sigma=p['prying']*F*(xF-bolt_x)/((b-2*hole)*t*t/6),
                direct_shear=0., hole_bearing_in_plane=0.)
    bolt['reserve'] = min(175/bolt['tensile_stress'],
                          allow/bolt['bearing'],
                          allow/math.sqrt(3)/bolt['punching'],
                          allow/bolt['foot_sigma'], selected['reserve'])
    bolt['passes'] = bolt['reserve'] >= 1
    rx, rd, rh, head = 41., 10., 10.5, 18.
    Nr = p['prying']*F*xF/(2*rx)
    rivet = dict(name='R', title='Заклёпочное', count=4, x=[14., rx],
                 y=[-22.5, 22.5], diameter=rd, hole=rh, head=head,
                 tensile_force=Nr, tensile_stress=Nr/(math.pi*rd**2/4),
                 bearing=Nr/(math.pi*(head**2-rh**2)/4),
                 punching=Nr/(math.pi*head*p['S1']),
                 foot_sigma=p['prying']*F*(xF-rx)/((b-2*rh)*t*t/6),
                 direct_shear=0., hole_bearing_in_plane=0.)
    rivet['reserve'] = min(allow/rivet['tensile_stress'],
                           allow/rivet['bearing'],
                           allow/math.sqrt(3)/rivet['punching'],
                           allow/rivet['foot_sigma'], selected['reserve'])
    rivet['passes'] = rivet['reserve'] >= 1
    e = xF-c/2
    glue = dict(name='G', title='Клеевое', length=c, width=b, thickness=0.2,
                mean_peel=F/(b*c),
                max_peel=F/(b*c)+6*F*e/(b*c*c),
                min_peel=F/(b*c)-6*F*e/(b*c*c),
                direct_shear=0., qualified_temperature_max=80.,
                reserve=None, passes=False,
                reason='400 °C outside the documented service temperature; no hot strength assigned')
    eps = p['alpha_mean']*(p['T']-p['T0'])
    thermal = dict(strain=eps, fully_restrained_elastic_stress=p['E400']*eps,
                   expansion={k: p[k]*eps for k in ['A', 'B', 'L1', 'L2']})
    # Maximum support setback at the chosen thickness, based on the base only.
    W = b*(p['S1']+p['doubler'])**2/6
    selected['max_support_offset'] = W/F*math.sqrt(
        allow**2-3*selected['tau']**2)-xF
    # Independent quadrature of assumed weld/adhesive traction distributions.
    xx = np.linspace(0, c, 10001)
    sg = F/(b*c)+12*F*e/(b*c**3)*(xx-c/2)
    integrated_force = float(np.trapezoid(sg*b, xx))
    integrated_moment = float(np.trapezoid(sg*b*(xx-c/2), xx))
    yy = np.linspace(-selected['total_thickness']/2,
                      selected['total_thickness']/2, 10001)
    Iquad = float(np.trapezoid(b*yy**2, yy))
    def base_equivalent(load):
        return eq(load*xF/W, 1.5*load/(b*selected['total_thickness']))
    half_load_reserve = allow/base_equivalent(F/2)
    full_load_reserve = allow/base_equivalent(F)
    checks = dict(weld_force_error=RA+RB-F,
                  weld_moment_error=RB*c-F*xF,
                  adhesive_force_relative_error=abs(integrated_force/F-1),
                  adhesive_moment_relative_error=abs(integrated_moment/(F*e)-1),
                  section_inertia_relative_error=abs(Iquad/selected['I']-1),
                  zero_load_stress=base_equivalent(0.),
                  reserve_scaling_relative_error=abs(half_load_reserve/(2*full_load_reserve)-1))
    assert abs(checks['weld_force_error']) < 1e-8
    assert abs(checks['weld_moment_error']) < 1e-8
    assert max(checks[k] for k in ['adhesive_force_relative_error',
        'adhesive_moment_relative_error', 'section_inertia_relative_error']) < 3e-8
    assert weld['reserve'] >= 1.2
    assert checks['zero_load_stress'] == 0.
    assert checks['reserve_scaling_relative_error'] < 1e-14
    assert not bolt['passes'] and not rivet['passes'] and not glue['passes']
    assert not base[0]['passes']
    return dict(parameters=p, derived=dict(footprint=c, load_x=xF, eccentricity=e,
                moment=F*xF, steel_allowable=allow, weld_allowable=aw),
                base_candidates=base, selected_base=selected,
                variants=[weld, bolt, rivet, glue], thermal=thermal, checks=checks,
                interpretation='L1/L2 are out-of-plane lengths; effective width=min(L1,L2). '
                'Clamp edge at x=0, force through upright mid-thickness. '
                'Geometry and a 200000 h comparison horizon are explicit design assumptions.')


def main():
    d = calculate()
    (ROOT/'results.json').write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')
    with (ROOT/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['Вариант', 'Резерв относительно допуска при 400 C',
                    'Допустим в принятой модели', 'Определяющее условие'])
        reasons = ['Шов основного соединения', 'Изгиб ослабленной полки',
                   'Изгиб полки и растяжение заклёпки', 'Температура вне области применения']
        for v, reason in zip(d['variants'], reasons):
            w.writerow([v['title'], '' if v['reserve'] is None else f"{v['reserve']:.6f}",
                        'да' if v['passes'] else 'нет', reason])
    print(json.dumps({v['name']: v['reserve'] for v in d['variants']}, ensure_ascii=False))
    print('All equilibrium and quadrature checks passed.')


if __name__ == '__main__':
    main()
