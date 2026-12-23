import unittest
from lightsail import choose, template


class Infrastructure(unittest.TestCase):
    def test_guard(self):
        good = dict(
            isActive=True,
            bundleId="test",
            cpuCount=2,
            ramSizeInGb=4,
            diskSizeInGb=80,
            price=24,
            publicIpv4AddressCount=1,
            supportedPlatforms=["LINUX_UNIX"],
        )
        for change in [
            dict(price=25),
            dict(publicIpv4AddressCount=0),
            dict(isActive=False),
            dict(ramSizeInGb=2),
        ]:
            with self.assertRaises(ValueError):
                choose([dict(good, **change)])
        ports = template(choose([good]))["Resources"]["Worker"]["Properties"][
            "Networking"
        ]["Ports"]
        self.assertEqual(len(ports), 1)
        self.assertEqual(ports[0]["Cidrs"], [])
        self.assertEqual(ports[0]["CidrListAliases"], ["lightsail-connect"])
