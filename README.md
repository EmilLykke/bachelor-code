# Forged Under Pressure: Understanding LLM Compression Limits for Cyber-Physical Systems

This repo contains code for two versions of the pruning method AMP: Attention Heads and MLP Pruning.
The original code can be found here: [AMP Github Repo](https://github.com/c2d-usp/Efficient-LLMs-with-AMP)

## What has changed?
The adapted versions contain package updates and changes to the code so that breaking dependencies usage are resolved.

It furhter extends the original per query pruning idea to a per KV-group.
Furhter details on what has changed can be read in the report, along with how it was adapted to the KV level pruning.

## Versions
The **Efficient-LLMs-with-AMP** folder contains the original code with updated packages.
This code was used for replicating the original test setup

The **Llama3-Efficient-LLMs-with-AMP** folder contains the extended code which includes the KV level pruning.

## Running the project
In both subfolders there is documentation on how to run the code, which is a process that has not been changed.