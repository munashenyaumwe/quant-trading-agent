"""Run from a trusted workstation with boto3. Default is read-only."""

import argparse, json
import boto3

REGION = "us-west-2"
NAME = "quant-paper"
BOOT = """#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y python3-venv git libgomp1
loginctl enable-linger ubuntu
touch /var/lib/quant-base-ready
"""


def choose(bundles):
    candidates = [
        b
        for b in bundles
        if b["isActive"]
        and b["cpuCount"] == 2
        and b["ramSizeInGb"] == 4
        and b["diskSizeInGb"] >= 80
        and 0 < b["price"] <= 24
        and b["publicIpv4AddressCount"] == 1
        and "LINUX_UNIX" in b["supportedPlatforms"]
        and "ipv6" not in b["bundleId"].lower()
    ]
    if not candidates:
        raise ValueError("No eligible $24 or cheaper IPv4 Linux bundle")
    return min(candidates, key=lambda b: b["price"])


def template(bundle):
    port = dict(
        FromPort=22,
        ToPort=22,
        Protocol="tcp",
        Cidrs=[],
        Ipv6Cidrs=[],
        CidrListAliases=["lightsail-connect"],
    )
    props = dict(
        InstanceName=NAME,
        BlueprintId="ubuntu_24_04",
        BundleId=bundle["bundleId"],
        UserData=BOOT,
        Networking=dict(Ports=[port]),
    )
    return {
        "Resources": {
            "Worker": {"Type": "AWS::Lightsail::Instance", "Properties": props}
        }
    }


def pages(api, method, key):
    args = {}
    while True:
        page = getattr(api, method)(**args)
        yield from page[key]
        if not page.get("nextPageToken"):
            break
        args = {"pageToken": page["nextPageToken"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply-account",
        help="Expected 12-digit AWS account number. Creates one billed instance.",
    )
    args = parser.parse_args()
    session = boto3.Session(region_name=REGION)
    account = session.client("sts").get_caller_identity()["Account"]
    if args.apply_account and account != args.apply_account:
        raise ValueError("Wrong AWS account")
    api = session.client("lightsail")
    bundle = choose(pages(api, "get_bundles", "bundles"))
    if not any(
        b["blueprintId"] == "ubuntu_24_04" and b["isActive"]
        for b in pages(api, "get_blueprints", "blueprints")
    ):
        raise ValueError("Ubuntu 24.04 unavailable")
    print(REGION, NAME, bundle["bundleId"], bundle["price"], "USD/month before extras")
    if not args.apply_account:
        return
    cf = session.client("cloudformation")
    result = cf.create_stack(
        StackName=NAME, TemplateBody=json.dumps(template(bundle)), OnFailure="ROLLBACK"
    )
    print(result["StackId"])
    cf.get_waiter("stack_create_complete").wait(StackName=NAME)
    ports = api.get_instance_port_states(instanceName=NAME)["portStates"]
    opened = [p for p in ports if p["state"] == "open"]
    if len(opened) != 1 or any(
        p["fromPort"] != 22
        or p["toPort"] != 22
        or p["protocol"] != "tcp"
        or p.get("cidrs")
        or p.get("ipv6Cidrs")
        or p.get("cidrListAliases") != ["lightsail-connect"]
        for p in opened
    ):
        raise RuntimeError("Inspect Lightsail firewall immediately: unexpected access")
    print("Firewall verified. Check cloud-init before installing the app.")


if __name__ == "__main__":
    main()
