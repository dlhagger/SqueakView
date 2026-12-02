"""Best-effort queue gauges sampled only inside the optional live worker."""
from .live_progress import mailbox_occupancy


def sample_live_queues(pipeline, config):
    cameras = []
    for index in range(config.num_cameras):
        queues = {}
        if index < len(config.live_mailboxes):
            queues['handoff'] = mailbox_occupancy(config.live_mailboxes[index])
        for key, name, enabled in (
            ('live_input', f'infer_queue{index}', True),
            ('preview', f'preview_queue{index}', index < len(config.preview_sockets)),
        ):
            sample = {'current': None, 'capacity': None, 'enabled': enabled}
            if enabled and pipeline is not None:
                try:
                    element = pipeline[name]
                    current = element.get('current-level-buffers')
                    capacity = element.get('max-size-buffers')
                    if type(current) is int and current >= 0:
                        sample['current'] = current
                    if type(capacity) is int and capacity > 0:
                        sample['capacity'] = capacity
                except Exception:
                    # Telemetry failure must never stop live processing.
                    pass
            queues[key] = sample
        cameras.append(queues)
    return cameras


def native_live_metrics_available():
    """A stale optional plugin must not disable otherwise working inference."""
    try:
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        return Gst.ElementFactory.find('squeakviewlivemetrics') is not None
    except Exception:
        return False
