#include <opencv2/opencv.hpp>
#include <vector>
#include <map>

using namespace std;
namespace tracker
{

struct Feature
{
    vector<int> image_ids;
    vector<cv::Point2f> pts;
    vector<cv::Point2f> norm_pts;
    int feat_id;
    cv::Scalar color;
    bool active;
    bool high_parallax;
    cv::Mat R_init;

    Feature()
    {}

    Feature(int id, const cv::Scalar col, cv::Mat R) : feat_id(id), color(col), active(true), high_parallax(false), R_init(R)
    {}

    ~Feature()
    {
        image_ids.clear();
        pts.clear();
        norm_pts.clear();
    }

    void update(cv::Point2f pt, cv::Point2f norm_pt, int img_id, bool parallax_exceeded)
    {
        image_ids.push_back(img_id);
        pts.push_back(pt);
        norm_pts.push_back(norm_pt);

        if(!high_parallax && parallax_exceeded)
            high_parallax = true;
    }

    void getLastSeen(cv::Point2f& pt)
    {
        pt = pts.back();
    }
};


struct FeatureManager
{
    map<int, Feature> feats;
    int current_id;
    cv::Mat K;
    cv::Mat K_inv;
    cv::RNG rng;
    vector<int> inactive_list;
    double parallax_threshold;

    FeatureManager() : current_id(0)
    {}
    
    FeatureManager(cv::Mat _K, double _parallax_threshold) : K(_K), K_inv(_K.inv()), parallax_threshold(_parallax_threshold), current_id(0) 
    {}

    ~FeatureManager()
    {
        clear_all();
    }

    void new_features(vector<cv::Point2f> pts_new, int img_id, const cv::Mat R_ij)
    {   
        cv::Mat pt(3,1,CV_64F);
        cv::Mat norm_pt3(3,1,CV_64F);
        cv::Point2f norm_pt;
 
        for(int i = 0; i < pts_new.size(); i++)
        {
            pt.at<double>(0,0) = pts_new[i].x;
            pt.at<double>(1,0) = pts_new[i].y;
            pt.at<double>(2,0) = 1.0;
            norm_pt3 = K_inv * pt;
            norm_pt = cv::Point2f(norm_pt3.at<double>(0,0), norm_pt3.at<double>(1,0));

            Feature new_feat(current_id, cv::Scalar(rng.uniform(0,255), rng.uniform(0,255), rng.uniform(0,255)), R_ij);
            new_feat.update(pts_new[i], norm_pt, img_id, false);
            feats[current_id++] = new_feat;
        }
    }

    void get_active_feats(vector<cv::Point2f>& feat_active, vector<int>& feat_ids)
    {
        Feature feat;
        for(auto map_feat : feats)
        {   
            feat = map_feat.second;
            if(!feat.active)
                continue;
            
            feat_active.push_back(feat.pts.back());
            feat_ids.push_back(feat.feat_id);
        }
    }

    void update_single(int feat_id, cv::Point2f new_pt, int img_id, cv::Mat R_ij)
    {
        cv::Mat pt(3,1,CV_64F);
        cv::Mat norm_pt3(3,1,CV_64F);
        cv::Point2f norm_pt;
        pt.at<double>(0,0) = new_pt.x;
        pt.at<double>(1,0) = new_pt.y;
        pt.at<double>(2,0) = 1.0;
        norm_pt3 = K_inv * pt;
        norm_pt = cv::Point2f(norm_pt3.at<double>(0,0), norm_pt3.at<double>(1,0));

        map<int, Feature>::iterator it = feats.find(feat_id);
        bool parallax_exceeded = false;
        //not convinced this is working...
        //find rotation-compensated parallax
        if(!it->second.high_parallax)
        {
            cv::Mat pt_i(3,1,CV_64F);
            cv::Mat pt_j_comp(3,1,CV_64F);
            pt_i.at<double>(0,0) = it->second.pts.front().x;
            pt_i.at<double>(1,0) = it->second.pts.front().y;
            pt_i.at<double>(2,0) = 1.0;

            pt_j_comp = K * it->second.R_init * R_ij.t() * norm_pt3;
            pt_j_comp = (1.0 / pt_j_comp.at<double>(2,0)) * pt_j_comp;
            double rot_comp_parallax = cv::norm(pt_i, pt_j_comp, cv::NORM_L2);

            if(rot_comp_parallax > parallax_threshold)
            {
                parallax_exceeded = true;
            }
        }
        it->second.update(new_pt, norm_pt, img_id, parallax_exceeded);
    }

    void label_inactive(vector<int> feat_ids, vector<uchar> found)
    {
        map<int, Feature>::iterator it;
        for(int i = 0; i < feat_ids.size(); i++)
        {
            if(found[i] != 1)
            {
                it = feats.find(feat_ids[i]);
                it->second.active = false;
                inactive_list.push_back(feat_ids[i]);
            }
        }
    }

    cv::Mat get_draw_img(cv::Mat img, int img_id)
    {
        cv::Mat draw;
        cv::cvtColor(img, draw, cv::COLOR_GRAY2BGR);

        vector<cv::Point2f> pts_visible;
        vector<cv::Scalar> colors;
        vector<bool> high_parallax;
        for(auto map_feat : feats)
        {
            if(map_feat.second.image_ids.back() == img_id)
            {
                pts_visible.push_back(map_feat.second.pts.back());
                colors.push_back(map_feat.second.color);
                high_parallax.push_back(map_feat.second.high_parallax);
            }
        }
        for(int i = 0; i < pts_visible.size(); i++)
        {
            cv::circle(draw, pts_visible[i], 4, colors[i], 2);
            if(high_parallax[i])
                cv::rectangle(draw, cv::Point2f(pts_visible[i].x-6, pts_visible[i].y-6), cv::Point2f(pts_visible[i].x+6, pts_visible[i].y+6), colors[i], 2);
        }
        return draw;
    }

    void clear_inactive()
    {
        map<int, Feature>::iterator it;
        for(int id : inactive_list)
        {
            it = feats.find(id);
            feats.erase(it);
        }
        inactive_list.clear();
    }

    void clear_all()
    {
        feats.clear();
    }
};


} //namespace tracker