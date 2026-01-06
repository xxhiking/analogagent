.subckt OpAmp vp vn vout vdd vss
* Slot 1
X_In vp vn net_tail vo1_p vo1_n PMOS_Diff_Pair_LowNoise
* Slot 2
X_Gain vo1_n vout vb2 NMOS_Common_Source_Simple

* Definitions
.subckt PMOS_Diff_Pair_LowNoise IN_P IN_N TAIL OUT_P OUT_N
M1 OUT_N IN_P TAIL vdd pmos w=10u l=1u
M2 OUT_P IN_N TAIL vdd pmos w=10u l=1u
.ends
.subckt NMOS_Common_Source_Simple IN OUT BIAS
M1 OUT IN vss vss nmos w=20u l=1u
M2 OUT BIAS vdd vdd pmos w=40u l=1u
.ends
.ends