"""Offline walkthrough. All inputs are illustrative, including the two model profiles."""

from evidroute import Evidence, Guard, Offer, route, select, verify_quotes


def main():
    sources = ["Vé ngày có giá 30.000 đồng.", "Vé tháng có giá 200.000 đồng.", "Ga mở lúc 5 giờ."]
    vectors = [[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1]]
    picked = select([0.93, 0.91, 0.48], [10, 12, 8], gap=0.04, budget=24)
    if not picked.indices:
        return "abstain"
    context = [sources[i] for i in picked.indices]
    evidence = Evidence([vectors[i] for i in picked.indices])
    query = evidence.score([0.98, 0.05, 0.02])
    if not query.accepts(max_residual=0.2, min_cosine=0.85):
        return "abstain"

    # Two requests, one shared cost ceiling. The second benefits more from an upgrade.
    pairs = [
        (Offer(1, 12000, 0.92), Offer(5, 54000, 0.96)),
        (Offer(1, 12000, 0.47), Offer(5, 54000, 0.89)),
    ]
    plan = route(pairs, budget=6, deadline_us=60000)
    print(f"Plan {plan.choices}, cost {plan.cost}, expected successes {plan.expected_successes}")
    guard = Guard(budget=6)
    for i, (pair, choice) in enumerate(zip(pairs, plan.choices, strict=True)):
        offer = pair[choice == "large"]
        step = guard.reserve(f"answer:{i}", cost=offer.cost, signal=offer.quality)
        if step.action != "continue":
            return step.reason
        # In an application only dispatch here. Simulate a correct and an altered quote.
        text = ["Vé ngày có giá 30.000 đồng.", "Vé tháng có giá 20.000 đồng."][i]
        checked = verify_quotes(context, [(i, text)])
        print(checked[0] if checked else "Không đủ bằng chứng.")
    return guard.reserve("extra", cost=1, signal=1).reason


if __name__ == "__main__":
    print("Stopped:", main())
