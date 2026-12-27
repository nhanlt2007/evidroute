"""Paired local exact-quote task. Network use requires explicit opt-in and stays on loopback."""

import argparse
import http.client
import json
import math
import platform
import statistics
from time import perf_counter_ns
from unicodedata import normalize

from evidroute import verify_quotes

UNITS = [
    "Vé tháng có giá 200.000 đồng.",
    "Không tăng giá vé tuyến số 7.",
    "Ga số 3 đóng cửa vào Chủ nhật.",
    "Mã tuyến xe buýt là 41.",
    "Chuyến cuối khởi hành lúc 22 giờ.",
    "Tuyến số 9 chỉ chạy vào ngày thường.",
    "The warranty expires in 2029.",
    "Refunds take 14 business days.",
    "The night train leaves from platform 6.",
    "Children under 12 need a ticket.",
    "The office closes at 17:30.",
    "The test set contains 64 examples.",
]


def cases():
    for i, text in enumerate(UNITS):
        sources = [text, UNITS[(i + 1) % len(UNITS)]]
        if i % 2:
            sources.reverse()
        yield sources, i % 2, text, True
        digit = next(c for c in text if c.isdigit())
        altered = text.replace(digit, str((int(digit) + 1) % 10), 1)
        yield sources, i % 2, altered, False


def local_llm(sources, index, quote):
    body = dict(
        model="minh-chung-qwen",
        input=json.dumps(dict(sources=sources, index=index, quote=quote), ensure_ascii=False),
        system_prompt="Is quote exactly the entire string sources[index] (zero-based), including digits and punctuation? Return only YES or NO.",
        max_output_tokens=8,
        temperature=0,
        reasoning="off",
        store=False,
        integrations=[],
    )
    conn = http.client.HTTPConnection("127.0.0.1", 1234, timeout=60)
    try:
        conn.request(
            "POST", "/api/v1/chat", json.dumps(body), {"Content-Type": "application/json"}
        )
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"judge HTTP {res.status}")
        result = json.loads(res.read(1048576))
    finally:
        conn.close()
    raw = next((o["content"] for o in result["output"] if o["type"] == "message"), "")
    return {"YES": True, "NO": False}.get(raw.strip().upper())


def local_check(sources, index, quote):
    return verify_quotes(sources, [(index, quote)]) is not None


def measure(fn, samples):
    fn(*samples[0][:3])
    times = []
    answers = []
    for _ in range(2):
        run = []
        for sources, index, quote, _ in samples:
            t = perf_counter_ns()
            answer = fn(sources, index, quote)
            times.append((perf_counter_ns() - t) / 1000)
            run.append(answer)
        answers.append(run)
    return dict(
        calls=len(times),
        median_us=round(statistics.median(times), 4),
        p95_us=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        correct=sum(
            x is item[3] for run in answers for x, item in zip(run, samples, strict=True)
        ),
        invalid=sum(x is None for run in answers for x in run),
        repeat_agreement=sum(a is not None and a is b for a, b in zip(*answers, strict=True)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-qwen",
        action="store_true",
        help="Send synthetic examples to the local Qwen endpoint",
    )
    args = parser.parse_args()
    samples = list(cases())
    assert all(quote == normalize("NFC", quote) for _, _, quote, _ in samples)
    result = dict(
        platform=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        pairs=len(samples),
    )
    if args.local_qwen:
        result["minh_chung_qwen"] = measure(local_llm, samples)
    result["evidroute"] = measure(local_check, samples)
    print(json.dumps(result, indent=2))
