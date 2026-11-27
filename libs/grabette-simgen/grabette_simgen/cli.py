"""`simgen` command line. Subcommands are added by later tasks."""
import click


@click.group()
def main():
    """Synthetic task/data generation from Grabette datasets."""
