"""The records' own interface over a real state server."""
import asyncio



def run_of(i, created_at):
    return {"base_model": "b", "created_at": created_at, "user_metadata": {"n": i}, "lora_rank": 0, "x": None}


def test_a_run_round_trips_and_an_update_changes_only_its_fields(records):
    async def main():
        await records.save_run("r", run_of(1, "2026-01-01T00:00:00"))
        assert await records.update_run("r", {"loaded_from": "é\n"}) is True
        assert await records.run("r") == {**run_of(1, "2026-01-01T00:00:00"), "training_run_id": "r", "loaded_from": "é\n"}
        assert await records.update_run("none", {"a": 1}) is False and await records.run("none") is None
    asyncio.run(main())


def test_a_late_delete_of_a_run_spares_a_later_one_of_the_same_id(records):
    """Catches the retried undo of a failed create removing the run of the create that followed it."""
    async def main():
        first, second = ({"training_run_id": "m", "created_at": f"2026-01-0{day}T00:00:00"} for day in (1, 2))
        await records.save_run("m", second)
        await records.delete_run(first)
        assert await records.run("m") == second
        await records.delete_run(second)
        assert await records.run("m") is None and await records.page_of_runs(5, 0) == ([], 0)
        await records.delete_run(second)
    asyncio.run(main())


def test_updates_of_different_fields_at_once_all_stay(records):
    async def main():
        await records.save_run("r", run_of(1, "2026-01-01T00:00:00"))
        await asyncio.gather(*(records.update_run("r", {f"f{i}": i}) for i in range(50)))
        run = await records.run("r")
        assert [run[f"f{i}"] for i in range(50)] == list(range(50))
    asyncio.run(main())


def test_pages_are_newest_first_with_ties_by_id_and_naive_times_read_as_utc(records):
    async def main():
        await records.save_run("a", run_of(1, "2026-01-01T00:00:00.000001"))
        await records.save_run("b", run_of(1, "2026-01-01T00:00:00.000002"))
        await records.save_run("c", run_of(1, "2026-01-01T02:00:00.000002+02:00"))
        pages = [await records.page_of_runs(2, 0), await records.page_of_runs(2, 2), await records.page_of_runs(2, 9)]
        assert [([r["training_run_id"] for r in runs], total) for runs, total in pages] == [(["c", "b"], 3), (["a"], 3), ([], 3)]
    asyncio.run(main())
