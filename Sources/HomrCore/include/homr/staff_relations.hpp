// Port of homr/staff_relations.py
#pragma once

#include "homr/model.hpp"

namespace homr {

std::vector<StaffPtr> join_pieces_with_model(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs);
std::vector<MultiStaff> group_staffs_with_model(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs);

// np.interp
double np_interp(double x, const std::vector<double>& xs, const std::vector<double>& ys);

}  // namespace homr
