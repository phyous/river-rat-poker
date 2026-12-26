//! The single frozen model from the transfer experiment. It adjusts the
//! opponent's range before the flop. Its inputs exclude all private cards,
//! community cards, player identities and earlier hands.
use crate::tree::Act;

const THETA: [f64; 72] = include!("../population/weights.json");
const CLASSES: usize = 169;
type Mass = [f64; CLASSES];

fn context(seat: usize, history: &[Act]) -> [f64; 6] {
    // The button acts first. A live preflop round ends with a call or
    // check. On a raised line the penultimate actor made the final raise.
    assert!(seat < 2 && history.len() >= 2 && history.last() == Some(&Act::Call));
    let mut bets = history.iter().filter_map(|a| match a {
        Act::Bet(chips) => Some(*chips as f64),
        _ => None,
    });
    let last = bets.next_back();
    [
        1.0,
        seat as f64 - 0.5,
        f64::from(last.is_some() && (history.len() - 2) % 2 == seat),
        f64::from(last.is_none()),
        f64::from(bets.next().is_some()),
        last.map_or(0.0, |v| ((v / 250.0).log2() / 3.0).clamp(-1.0, 1.0)),
    ]
}

fn count(c: usize) -> f64 {
    // Pairs have 6 combinations, suited hands 4, and offsuit hands 12.
    match (c / 13).cmp(&(c % 13)) {
        std::cmp::Ordering::Equal => 6.0,
        std::cmp::Ordering::Greater => 4.0,
        std::cmp::Ordering::Less => 12.0,
    }
}

fn forecast(mut base: Mass, seat: usize, history: &[Act]) -> Mass {
    let ctx = context(seat, history);
    let total = base.iter().sum::<f64>();
    let mut shifts = [0.0; CLASSES];
    let mut center = 0.0;
    for (c, p) in base.iter_mut().enumerate() {
        *p /= total;
        let (i, j) = (c / 13, c % 13);
        let hi = i.max(j) as f64 / 6.0 - 1.0;
        let lo = i.min(j) as f64 / 6.0 - 1.0;
        let pair = f64::from(i == j);
        let suited = f64::from(i > j);
        let strength = 0.65 * hi + 0.35 * lo + 0.55 * pair + 0.12 * suited;
        let density = (*p / (count(c) / 1326.0)).ln().clamp(-2.0, 3.0);
        let features = [
            hi,
            lo,
            pair,
            suited,
            f64::from(i.max(j) == 12),
            f64::from(i.abs_diff(j) == 1),
            strength,
            strength * strength,
            density,
            f64::from(density < -1.0),
            density.max(0.0),
            strength * density,
        ];
        // Coefficients are ordered by hand feature, then betting context.
        for (f, row) in features.iter().zip(THETA.chunks_exact(ctx.len())) {
            for (x, w) in ctx.iter().zip(row) {
                shifts[c] += f * x * w;
            }
        }
        center += *p * shifts[c];
    }
    let tilted: Mass =
        std::array::from_fn(|c| base[c] * (shifts[c] - center).clamp(-3.0, 3.0).exp());
    let z = tilted.iter().sum::<f64>();
    std::array::from_fn(|c| 0.9 * tilted[c] / z + 0.1 * base[c])
}

/// G4 has already mixed in 20% of its original range. Aggregate in f64,
/// shift class probabilities, then redistribute uniformly within a class.
/// The regular street transition removes combinations blocked by the flop.
pub(super) fn adjust(range: &mut [f32], classes: &[u8], seat: usize, history: &[Act]) {
    assert_eq!((range.len(), classes.len()), (1326, 1326));
    let mut base = [0.0; CLASSES];
    for (&p, &class) in range.iter().zip(classes) {
        base[class as usize] += p as f64;
    }
    let q = forecast(base, seat, history);
    let z = q.iter().sum::<f64>();
    for (p, &class) in range.iter_mut().zip(classes) {
        let c = class as usize;
        *p = (q[c] / (z * count(c))) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Act::{Bet, Call};

    #[test]
    fn matches_frozen_reference() {
        // Independent NumPy forecasts on this synthetic distribution. Check
        // limps, both raiser positions, reraises, and a clipped bet size.
        let base: Mass = std::array::from_fn(|i| (1 + (7 * i + 3) % 53) as f64);
        let classes = [0, 1, 12, 13, 51, 125, 166, 168];
        for (seat, line, expected) in [
            (
                0,
                vec![Call, Call],
                [
                    0.007628358795304287,
                    0.01191358611447156,
                    0.010336365939241466,
                    0.0034238899901698587,
                    0.009079827190015873,
                    0.0024869782200664615,
                    0.002106002129320405,
                    0.0008520383674421581,
                ],
            ),
            (
                1,
                vec![Bet(250), Call],
                [
                    0.0008549414518766081,
                    0.001159522146461543,
                    0.010887566481290691,
                    0.0024168333068257265,
                    0.01436894864031267,
                    0.007537173661613416,
                    0.011469286740128091,
                    0.005100799968789632,
                ],
            ),
            (
                0,
                vec![Bet(337), Bet(1011), Call],
                [
                    0.001046897025732814,
                    0.0010578662992392148,
                    0.004307049820719049,
                    0.003389728138187563,
                    0.007130335786995696,
                    0.011528962027696163,
                    0.013024174052269095,
                    0.00872062249062978,
                ],
            ),
            (
                0,
                vec![Call, Bet(477), Bet(3200), Call],
                [
                    0.0005643641886176054,
                    0.0006102861476069837,
                    0.0035801425686029726,
                    0.0021767249786541765,
                    0.0063895409166306715,
                    0.011175609121040661,
                    0.01164946890029634,
                    0.016070452532155867,
                ],
            ),
        ] {
            let q = forecast(base, seat, &line);
            assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-13);
            assert!(q.iter().all(|&p| p > 0.0));
            for (c, value) in classes.into_iter().zip(expected) {
                assert!((q[c] - value).abs() < 1e-13, "{line:?} class {c}");
            }
        }
    }

    #[test]
    fn preserves_class_masses_over_all_holdings() {
        use crate::{cards::combos, net::class_of};
        let classes: Vec<_> = combos().iter().map(|&(a, b)| class_of(a, b)).collect();
        let mut range = [1.0_f32 / 1326.0; 1326];
        let q = forecast(
            std::array::from_fn(|c| count(c) / 1326.0),
            1,
            &[Bet(250), Call],
        );
        adjust(&mut range, &classes, 1, &[Bet(250), Call]);
        let mut reconstructed = [0.0; CLASSES];
        for (p, class) in range.into_iter().zip(classes) {
            let c = class as usize;
            assert_eq!(p, (q[c] / count(c)) as f32);
            reconstructed[c] += p as f64;
        }
        for (p, expected) in reconstructed.into_iter().zip(q) {
            assert!((p - expected).abs() < 1e-8);
        }
        // Example classes from the reference, starting at a uniform deal.
        assert!((reconstructed[1] - 0.002673434335505926).abs() < 1e-9);
        assert!((reconstructed[13] - 0.001573091595280053).abs() < 1e-9);
        assert!((reconstructed[168] - 0.005500204375726226).abs() < 1e-9);
    }
}
