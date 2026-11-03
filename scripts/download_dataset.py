import concurrent.futures
import pathlib
from typing import Callable

import requests
import rich
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
)

DOWNLOAD_DIR = "dataset"
shard_name: Callable[[int], str] = lambda index: f"shard_{index:05d}.parquet"


def download_file(
    progress: Progress, task_id: TaskID, download_info: tuple[str, str]
) -> tuple[bool, str, str]:
    progress.update(task_id, visible=True)
    url, file_path = download_info
    full_path = pathlib.Path(DOWNLOAD_DIR) / file_path
    full_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    if response.status_code == requests.codes.NOT_FOUND:
        progress.update(task_id, visible=False)
        return False, url, f"Failed with status 404"

    total_size = int(response.headers.get("content-length", 0))
    progress.update(task_id, total=total_size)

    with open(full_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 512):
            if not chunk:
                break

            f.write(chunk)
            progress.update(task_id, advance=len(chunk))

    progress.update(task_id, visible=False)
    return True, url, f"Successfully downloaded to {file_path}"


def get_parquets(repo_id: str, subset: str, split: str, max_shard: int = -1):
    api_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet"

    response = requests.get(api_url)
    if response.status_code == requests.codes.NOT_FOUND:
        raise Exception(f"{requests.codes.NOT_FOUND}: {response.json()['error']}")

    info = response.json()
    if subset not in info:
        raise Exception(
            f'subset "{subset}" not in repo "{repo_id}". Choices are {list(info.keys())}'
        )

    if split not in info[subset]:
        raise Exception(
            f'split "{split}" not in subset "{subset}" of repo "{repo_id}". Choices are {list(info[subset].keys())}'
        )

    max_shard = len(info[subset][split]) if max_shard == -1 else max_shard
    return [
        (parquet_link, f"{repo_id}/{subset}_{split}_{i}.parquet")
        for i, parquet_link in enumerate(info[subset][split])
        if i < max_shard
    ]


def main():
    pathlib.Path(DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)

    links: list[tuple[str, str]] = []
    links.extend(
        get_parquets("karpathy/fineweb-edu-100b-shuffle", "default", "train", 240)
    )
    links.extend(get_parquets("openai/gsm8k", "main", "train"))
    links.extend(get_parquets("openai/gsm8k", "main", "test"))
    links.extend(get_parquets("cais/mmlu", "all", "auxiliary_train"))
    links.extend(get_parquets("cais/mmlu", "all", "test"))
    links.extend(get_parquets("HuggingFaceTB/smol-smoltalk", "default", "train"))
    links.extend(get_parquets("HuggingFaceTB/smol-smoltalk", "default", "test"))

    with (
        Progress(
            TextColumn("[bold blue]{task.fields[filename]}", justify="left"),
            DownloadColumn(),
        ) as progress,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
    ):
        futures = [
            executor.submit(
                download_file,
                progress,
                progress.add_task(
                    "download",
                    start=False,
                    visible=False,
                    filename=pathlib.Path(info[1]).name,
                ),
                info,
            )
            for info in links
        ]

        results = [
            future.result() for future in concurrent.futures.as_completed(futures)
        ]

    console = rich.console.Console()
    # Print summary
    console.print("\n[bold]Download Summary:[/bold]")
    successful = sum(1 for success, _, _ in results if success)
    failed = len(results) - successful

    console.print(f"[green]✓ Successful: {successful}[/green]")
    console.print(f"[red]✗ Failed: {failed}[/red]\n")

    # Print details of failed downloads
    if failed > 0:
        console.print("[bold red]Failed downloads:[/bold red]")
        for success, filename, message in results:
            if not success:
                console.print(f"  [red]• {filename}: {message}[/red]")


if __name__ == "__main__":
    main()
