import time

from data.streaming.events import EventStreamBroker, MarketEvent


def test_market_event_schema() -> None:
    event = MarketEvent(
        event_type="volatility_spike",
        symbol="ETH-USD",
        timestamp=time.time(),
        data={"prev_vol": 0.12, "curr_vol": 0.45}
    )
    assert event.event_type == "volatility_spike"
    assert event.data["curr_vol"] == 0.45


def test_event_stream_publish_subscribe() -> None:
    broker = EventStreamBroker()
    received_events = []

    def handler(event: MarketEvent) -> None:
        received_events.append(event)

    broker.subscribe("model_drift_topic", handler)
    
    event = MarketEvent(
        event_type="model_drift_detected",
        symbol="SPY",
        timestamp=time.time(),
        data={"psi": 0.28}
    )
    
    # Publish and check if locally delivered
    assert broker.publish("model_drift_topic", event) is True
    assert len(received_events) == 1
    assert received_events[0].event_type == "model_drift_detected"
    assert received_events[0].data["psi"] == 0.28
