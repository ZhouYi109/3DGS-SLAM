#include "core/gs3d/gs_mapping.h"
#include "packet.h"
#include <glog/logging.h>

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr=true;
    using namespace lightning;
    gs3d::GSMapping gs;
    if(!gs.Init(argv[2]) || !gs.IsOfflineNDTMode()) return 3;
    CloudPtr cloud(new PointCloudType);
    std::ifstream list(std::string(argv[1])+"/frames.txt");
    std::string name;
    while(list>>name) {
        Packet p(argv[1],"lm",name);
        auto f=std::make_shared<GSFrame>();
        f->timestamp_=p.t[0];
        f->T_w_cam_=SE3(Eigen::Quaterniond(p.t[7],p.t[4],p.t[5],p.t[6]),Vec3d(p.t[1],p.t[2],p.t[3]));
        f->image_bgr_=p.image;
        f->sparse_depth_=p.depth;
        for(const auto& a:p.points) {
            PointType pt;
            pt.x=a.x; pt.y=a.y; pt.z=a.z; pt.intensity=0; pt.time=p.t[0];
            cloud->push_back(pt);
        }
        gs.PushFrame(f);
    }
    if(cloud->empty()) return 4;
    gs.BuildOfflineFromNDT(cloud,{},argv[3]);
    gs.Quit();
}
