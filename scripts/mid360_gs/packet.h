#pragma once
#include <fstream>
#include <stdexcept>
#include <vector>
#include <opencv2/imgcodecs.hpp>

struct Sample {
    float x,y,z,r,g,b,u,v,depth;
};
struct Packet {
    double t[8]; // seconds, camera position xyz, orientation xyzw in the LIO world
    cv::Mat image, depth;
    std::vector<Sample> points;
    Packet(const std::string& dir,const std::string& tag,const std::string& name) {
        image=cv::imread(dir+"/images/"+name);
        if(image.empty()) throw std::runtime_error(name);
        depth=cv::Mat::zeros(image.size(),CV_32FC1);
        std::ifstream in(dir+"/"+tag+"/"+name+".bin",std::ios::binary);
        in.exceptions(std::ios::failbit|std::ios::badbit);
        in.read(reinterpret_cast<char*>(t),sizeof(t));
        int n;
        in.read(reinterpret_cast<char*>(&n),sizeof(n));
        if(n<=0 || n>image.rows*image.cols) throw std::runtime_error("invalid count");
        points.resize(n);
        in.read(reinterpret_cast<char*>(points.data()),n*sizeof(Sample));
        for(const auto& p:points) {
            if(!(p.u>=0 && p.u<image.cols && p.v>=0 && p.v<image.rows && p.depth>0))
                throw std::runtime_error("invalid projection");
            depth.at<float>(int(p.v),int(p.u))=p.depth;
        }
    }
};
