#include <fstream>
#include <iomanip>
#include <glog/logging.h>
#include "core/lio/laser_mapping.h"
#include "wrapper/bag_io.h"

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    lightning::LaserMapping lio;
    if (!lio.Init(argv[2])) return 3;
    std::ofstream out(argv[3]);
    if (!out) return 4;
    out << std::fixed << std::setprecision(9);
    double last = -1;
    auto update = [&]() {
        if (!lio.Run()) return;
        const auto s = lio.GetState();
        if (s.timestamp_ <= last) return;
        last = s.timestamp_;
        const auto pose = s.GetPose();
        out << last << " " << pose.translation().transpose() << " "
            << pose.unit_quaternion().coeffs().transpose() << "\n";
    };
    lightning::RosbagIO bag(argv[1]);
    bag.AddImuHandle("/livox/imu", [&](lightning::IMUPtr imu) {
        lio.ProcessIMU(imu);
        return true;
    }).AddLivoxCloudHandle("/livox/lidar", [&](auto cloud) {
        lio.ProcessPointCloud2(cloud);
        update();
        return true;
    }).Go();
    update();
    out.flush();
    return last > 0 && out.good() ? 0 : 5;
}
