.subckt OpAmp vp vn vout vdd vss
* Slot 1: Input Stage
X_In vp vn net_tail vo1_p vo1_n NMOS_Diff_Pair_HighSpeed
* Slot 2: Gain Stage
X_Gain vo1_n vout vb2 NMOS_Common_Source_Simple

* Definitions
.subckt NMOS_Diff_Pair_HighSpeed IN_P IN_N TAIL OUT_P OUT_N
M1 OUT_N IN_P TAIL vss nmos w=5u l=0.5u
M2 OUT_P IN_N TAIL vss nmos w=5u l=0.5u
.ends
.subckt NMOS_Common_Source_Simple IN OUT BIAS
M1 OUT IN vss vss nmos w=20u l=1u
M2 OUT BIAS vdd vdd pmos w=40u l=1u
.ends
.ends