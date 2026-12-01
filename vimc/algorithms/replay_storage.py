from pathlib import Path
from ..storage import save_pickle, read_pickle


class ReplayStorage:
    def bind_storage(self, root):
        self.storage_root = Path(root)
        self.replay_chunks = []
        self.replay_saved = 0

    def persist_replay(self, arrays, size, metadata):
        if not self.cfg.get("incremental_replay") or not hasattr(self, "storage_root"):
            return None
        if size < self.replay_saved:
            raise ValueError("Append-only replay cannot wrap")
        if size > self.replay_saved:
            start = self.replay_saved
            relative = f"replay_chunks/{len(self.replay_chunks):06d}.pkl"
            digest = save_pickle(
                self.storage_root / relative,
                {k: v[start:size] for k, v in arrays.items()},
            )
            self.replay_chunks.append(
                dict(file=relative, sha256=digest, start=start, stop=size)
            )
            self.replay_saved = size
        return dict(
            external_replay=True,
            chunks=list(self.replay_chunks),
            size=size,
            metadata=metadata,
        )

    def restore_replay(self, state, arrays):
        if not hasattr(self, "storage_root"):
            raise ValueError("External replay needs its run storage directory")
        stop = 0
        for chunk in state["chunks"]:
            if (
                chunk["start"] != stop
                or not chunk["file"].startswith("replay_chunks/")
                or ".." in Path(chunk["file"]).parts
            ):
                raise ValueError("Invalid replay chunk chain")
            data = read_pickle(self.storage_root / chunk["file"], chunk["sha256"])
            for key, array in arrays.items():
                value = data[key]
                if len(value) != chunk["stop"] - stop:
                    raise ValueError("Invalid replay chunk length")
                array[stop : chunk["stop"]] = value
            stop = chunk["stop"]
        if stop != state["size"]:
            raise ValueError("Incomplete replay checkpoint")
        self.replay_chunks = list(state["chunks"])
        self.replay_saved = stop
        return state["metadata"]
