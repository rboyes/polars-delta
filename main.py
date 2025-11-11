import hashlib
import os

import polars as pl
from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from sklearn import datasets

from deltalake import DeltaTable

if __name__ == "__main__":
    load_dotenv()

    print(
        f"Setting up Azure blob storage container {os.getenv('AZURE_STORAGE_CONTAINER_NAME')}"
    )
    blob_service_client = BlobServiceClient.from_connection_string(
        os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    )

    try:
        blob_service_client.create_container(os.getenv("AZURE_STORAGE_CONTAINER_NAME"))
    except ResourceExistsError:
        print(
            f"Container {os.getenv('AZURE_STORAGE_CONTAINER_NAME')} already exists, continuing..."
        )
        pass

    print("Loading 20 newsgroups dataset into a polars dataFrame")
    newsgroups = datasets.fetch_20newsgroups(subset="all")
    df = (
        pl.DataFrame(
            {
                "newsgroup_data": newsgroups.data,
                "newsgroup_target": [
                    newsgroups.target_names[t] for t in newsgroups.target
                ],
            }
        )
        .with_columns(
            pl.col("newsgroup_data")
            .map_elements(lambda x: hashlib.md5(str(x).encode()).hexdigest())
            .alias("id")
        )
        .select("id", "newsgroup_data", "newsgroup_target")
    )

    azure_path = (
        f"azure://{os.getenv('AZURE_STORAGE_CONTAINER_NAME')}/newsgroups-delta/"
    )

    storage_options = {
        "azure_storage_account_name": os.getenv("AZURE_STORAGE_ACCOUNT_NAME", ""),
        "azure_storage_account_key": os.getenv("AZURE_STORAGE_ACCOUNT_KEY", ""),
        "azure_storage_use_emulator": "true",
        "azure_use_https": "false",
    }

    print(f"Writing out initial dataframe to delta of shape {df.shape}")
    df.write_delta(
        azure_path,
        mode="overwrite",
        delta_write_options={"partition_by": ["newsgroup_target"]},
        storage_options=storage_options,
    )

    print("Reading back in a sample of the written delta table")
    read_df = (
        pl.scan_delta(azure_path, storage_options=storage_options).collect().sample(10)
    )
    print(read_df)

    merger = (
        read_df.write_delta(
            azure_path,
            mode="merge",
            delta_merge_options={
                "predicate": (
                    "target.id = source.id AND target.newsgroup_target = source.newsgroup_target"
                ),
                "source_alias": "source",
                "target_alias": "target",
            },
            storage_options=storage_options,
        )
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )

    print("Merging the data back into the delta table")
    merge_results = merger.execute()

    print(f"Merged results: {merge_results}")
    merged_df = pl.scan_delta(azure_path, storage_options=storage_options).collect()
    print(f"Sample of merged dataframe: {merged_df.sample(10)}")

    print("Optimizing and vacuuming the delta table...")
    delta_table = DeltaTable(azure_path, storage_options=storage_options)
    compact_results = delta_table.optimize.compact()
    print(f"Compaction results: {compact_results}")
    vacuum_results = delta_table.vacuum()
    print(f"Vacuum results: {vacuum_results}")
