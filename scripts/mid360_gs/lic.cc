// Reuse the upstream mapping routine, including evaluation and PLY export.
// Replace the ROS queue consumer with a deterministic offline packet reader.
#include "packet.h"
#include "mapping.h"
#include "gaussian.h"
#include <atomic>
#include <cstdlib>
std::atomic<bool> exit_flag(false),gaussians_initialized(false);
std::mutex m_buf;
std::string root;
std::ifstream names;

bool getAlignedData(Frame& frame) {
    std::string name;
    if(!(names>>name)) { exit_flag=true; return false; }
    Packet p(root,"fast",name);
    std_msgs::Header h;
    h.stamp.fromSec(p.t[0]);
    frame.image_msg=cv_bridge::CvImage(h,"bgr8",p.image).toImageMsg();
    frame.depth_msg=cv_bridge::CvImage(h,"32FC1",p.depth).toImageMsg();
    geometry_msgs::PoseStampedPtr pose(new geometry_msgs::PoseStamped);
    pose->header=h;
    auto& pos=pose->pose.position;
    pos.x=p.t[1]; pos.y=p.t[2]; pos.z=p.t[3];
    auto& q=pose->pose.orientation;
    q.x=p.t[4]; q.y=p.t[5]; q.z=p.t[6]; q.w=p.t[7];
    frame.pose_msg=pose;
    pcl::PointCloud<pcl::PointXYZRGB> cloud;
    for(const auto& a:p.points) {
        pcl::PointXYZRGB pt;
        pt.x=a.x; pt.y=a.y; pt.z=a.z; pt.r=a.r; pt.g=a.g; pt.b=a.b;
        cloud.push_back(pt);
    }
    sensor_msgs::PointCloud2Ptr msg(new sensor_msgs::PointCloud2);
    pcl::toROSMsg(cloud,*msg);
    msg->header=h;
    frame.point_msg=msg;
    return true;
}

#include "official_mapping.inc"
int main(int argc,char** argv) {
    if(argc!=5) return 2;
    root=argv[1];
    names.open(root+"/frames.txt");
    if(!names) return 3;
    mapping(YAML::LoadFile(argv[2]),argv[3],argv[4]);
}
