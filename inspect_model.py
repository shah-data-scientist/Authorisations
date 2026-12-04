from role_recommender.mining.probabilistic import ProbabilisticRoleMiner
m = ProbabilisticRoleMiner.load('models/role_miner_15roles.joblib')
print('Valid system IDs:', m.resource_index[:5])
print('Valid user IDs:', m.user_index[:3])
