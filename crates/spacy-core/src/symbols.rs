//! Fixed reserved symbol identifiers matching Python spaCy's `symbols.pxd` and `symbols.pyx`.
//!
//! Reserved symbols occupy integer IDs `0..=456` (`457` total entries) and are
//! consulted as a built-in lookup table by [`crate::strings::StringStore`].

use crate::typedefs::SymbolId;

// DD:DQ-30 — Expose open-ended symbol constants and lookup functions using SymbolId (u64).
// DD:DQ-31 — Preserve exact integer IDs from original spacy/symbols.pxd and spacy/symbols.pyx.

/// Total number of reserved built-in spaCy symbols (`0..=456`).
pub const SYMBOL_COUNT: usize = 457;

/// Empty string symbol (`""`, ID `0`).
pub const NIL: SymbolId = 0;
/// `IS_ALPHA` symbol (`1`).
pub const IS_ALPHA: SymbolId = 1;
/// `IS_ASCII` symbol (`2`).
pub const IS_ASCII: SymbolId = 2;
/// `IS_DIGIT` symbol (`3`).
pub const IS_DIGIT: SymbolId = 3;
/// `IS_LOWER` symbol (`4`).
pub const IS_LOWER: SymbolId = 4;
/// `IS_PUNCT` symbol (`5`).
pub const IS_PUNCT: SymbolId = 5;
/// `IS_SPACE` symbol (`6`).
pub const IS_SPACE: SymbolId = 6;
/// `IS_TITLE` symbol (`7`).
pub const IS_TITLE: SymbolId = 7;
/// `IS_UPPER` symbol (`8`).
pub const IS_UPPER: SymbolId = 8;
/// `LIKE_URL` symbol (`9`).
pub const LIKE_URL: SymbolId = 9;
/// `LIKE_NUM` symbol (`10`).
pub const LIKE_NUM: SymbolId = 10;
/// `LIKE_EMAIL` symbol (`11`).
pub const LIKE_EMAIL: SymbolId = 11;
/// `IS_STOP` symbol (`12`).
pub const IS_STOP: SymbolId = 12;
/// `IS_OOV_DEPRECATED` symbol (`13`).
pub const IS_OOV_DEPRECATED: SymbolId = 13;
/// `IS_BRACKET` symbol (`14`).
pub const IS_BRACKET: SymbolId = 14;
/// `IS_QUOTE` symbol (`15`).
pub const IS_QUOTE: SymbolId = 15;
/// `IS_LEFT_PUNCT` symbol (`16`).
pub const IS_LEFT_PUNCT: SymbolId = 16;
/// `IS_RIGHT_PUNCT` symbol (`17`).
pub const IS_RIGHT_PUNCT: SymbolId = 17;
/// `IS_CURRENCY` symbol (`18`).
pub const IS_CURRENCY: SymbolId = 18;
/// First custom user flag symbol (`19`).
pub const FLAG19: SymbolId = 19;
/// Last custom user flag symbol (`63`).
pub const FLAG63: SymbolId = 63;

/// `ID` symbol (`64`).
pub const ID: SymbolId = 64;
/// `ORTH` symbol (`65`).
pub const ORTH: SymbolId = 65;
/// `LOWER` symbol (`66`).
pub const LOWER: SymbolId = 66;
/// `NORM` symbol (`67`).
pub const NORM: SymbolId = 67;
/// `SHAPE` symbol (`68`).
pub const SHAPE: SymbolId = 68;
/// `PREFIX` symbol (`69`).
pub const PREFIX: SymbolId = 69;
/// `SUFFIX` symbol (`70`).
pub const SUFFIX: SymbolId = 70;
/// `LENGTH` symbol (`71`).
pub const LENGTH: SymbolId = 71;
/// `CLUSTER` symbol (`72`).
pub const CLUSTER: SymbolId = 72;
/// `LEMMA` symbol (`73`).
pub const LEMMA: SymbolId = 73;
/// `POS` symbol (`74`).
pub const POS: SymbolId = 74;
/// `TAG` symbol (`75`).
pub const TAG: SymbolId = 75;
/// `DEP` symbol (`76`).
pub const DEP: SymbolId = 76;
/// `ENT_IOB` symbol (`77`).
pub const ENT_IOB: SymbolId = 77;
/// `ENT_TYPE` symbol (`78`).
pub const ENT_TYPE: SymbolId = 78;
/// `HEAD` symbol (`79`).
pub const HEAD: SymbolId = 79;
/// `SENT_START` symbol (`80`).
pub const SENT_START: SymbolId = 80;
/// `SPACY` symbol (`81`).
pub const SPACY: SymbolId = 81;
/// `PROB` symbol (`82`).
pub const PROB: SymbolId = 82;
/// `LANG` symbol (`83`).
pub const LANG: SymbolId = 83;

/// Universal POS `ADJ` (`84`).
pub const ADJ: SymbolId = 84;
/// Universal POS `ADP` (`85`).
pub const ADP: SymbolId = 85;
/// Universal POS `ADV` (`86`).
pub const ADV: SymbolId = 86;
/// Universal POS `AUX` (`87`).
pub const AUX: SymbolId = 87;
/// Universal POS `CONJ` (`88`).
pub const CONJ: SymbolId = 88;
/// Universal POS `CCONJ` (`89`).
pub const CCONJ: SymbolId = 89;
/// Universal POS `DET` (`90`).
pub const DET: SymbolId = 90;
/// Universal POS `INTJ` (`91`).
pub const INTJ: SymbolId = 91;
/// Universal POS `NOUN` (`92`).
pub const NOUN: SymbolId = 92;
/// Universal POS `NUM` (`93`).
pub const NUM: SymbolId = 93;
/// Universal POS `PART` (`94`).
pub const PART: SymbolId = 94;
/// Universal POS `PRON` (`95`).
pub const PRON: SymbolId = 95;
/// Universal POS `PROPN` (`96`).
pub const PROPN: SymbolId = 96;
/// Universal POS `PUNCT` (`97`).
pub const PUNCT: SymbolId = 97;
/// Universal POS `SCONJ` (`98`).
pub const SCONJ: SymbolId = 98;
/// Universal POS `SYM` (`99`).
pub const SYM: SymbolId = 99;
/// Universal POS `VERB` (`100`).
pub const VERB: SymbolId = 100;
/// Universal POS `X` (`101`).
pub const X: SymbolId = 101;
/// Universal POS `EOL` (`102`).
pub const EOL: SymbolId = 102;
/// Universal POS `SPACE` (`103`).
pub const SPACE: SymbolId = 103;

/// Entity label `PERSON` (`380`).
pub const PERSON: SymbolId = 380;
/// Entity label `NORP` (`381`).
pub const NORP: SymbolId = 381;
/// Entity label `FACILITY` (`382`).
pub const FACILITY: SymbolId = 382;
/// Entity label `ORG` (`383`).
pub const ORG: SymbolId = 383;
/// Entity label `GPE` (`384`).
pub const GPE: SymbolId = 384;
/// Entity label `LOC` (`385`).
pub const LOC: SymbolId = 385;
/// Entity label `PRODUCT` (`386`).
pub const PRODUCT: SymbolId = 386;
/// Entity label `EVENT` (`387`).
pub const EVENT: SymbolId = 387;
/// Entity label `WORK_OF_ART` (`388`).
pub const WORK_OF_ART: SymbolId = 388;
/// Entity label `LANGUAGE` (`389`).
pub const LANGUAGE: SymbolId = 389;
/// Entity label `LAW` (`390`).
pub const LAW: SymbolId = 390;
/// Entity label `DATE` (`391`).
pub const DATE: SymbolId = 391;
/// Entity label `TIME` (`392`).
pub const TIME: SymbolId = 392;
/// Entity label `PERCENT` (`393`).
pub const PERCENT: SymbolId = 393;
/// Entity label `MONEY` (`394`).
pub const MONEY: SymbolId = 394;
/// Entity label `QUANTITY` (`395`).
pub const QUANTITY: SymbolId = 395;
/// Entity label `ORDINAL` (`396`).
pub const ORDINAL: SymbolId = 396;
/// Entity label `CARDINAL` (`397`).
pub const CARDINAL: SymbolId = 397;

/// Dependency label `acomp` (`398`).
pub const ACOMP: SymbolId = 398;
/// Dependency label `advcl` (`399`).
pub const ADVCL: SymbolId = 399;
/// Dependency label `advmod` (`400`).
pub const ADVMOD: SymbolId = 400;
/// Dependency label `agent` (`401`).
pub const AGENT: SymbolId = 401;
/// Dependency label `amod` (`402`).
pub const AMOD: SymbolId = 402;
/// Dependency label `appos` (`403`).
pub const APPOS: SymbolId = 403;
/// Dependency label `attr` (`404`).
pub const ATTR: SymbolId = 404;
/// Dependency label `aux` (`405`).
pub const AUX_DEP: SymbolId = 405;
/// Dependency label `auxpass` (`406`).
pub const AUXPASS: SymbolId = 406;
/// Dependency label `cc` (`407`).
pub const CC: SymbolId = 407;
/// Dependency label `ccomp` (`408`).
pub const CCOMP: SymbolId = 408;
/// Dependency label `complm` (`409`).
pub const COMPLM: SymbolId = 409;
/// Dependency label `conj` (`410`).
pub const CONJ_DEP: SymbolId = 410;
/// Dependency label `cop` (`411`).
pub const COP: SymbolId = 411;
/// Dependency label `csubj` (`412`).
pub const CSUBJ: SymbolId = 412;
/// Dependency label `csubjpass` (`413`).
pub const CSUBJPASS: SymbolId = 413;
/// Dependency label `dep` (`414`).
pub const DEP_LABEL: SymbolId = 414;
/// Dependency label `det` (`415`).
pub const DET_DEP: SymbolId = 415;
/// Dependency label `dobj` (`416`).
pub const DOBJ: SymbolId = 416;
/// Dependency label `expl` (`417`).
pub const EXPL: SymbolId = 417;
/// Dependency label `hmod` (`418`).
pub const HMOD: SymbolId = 418;
/// Dependency label `hyph` (`419`).
pub const HYPH: SymbolId = 419;
/// Dependency label `infmod` (`420`).
pub const INFMOD: SymbolId = 420;
/// Dependency label `intj` (`421`).
pub const INTJ_DEP: SymbolId = 421;
/// Dependency label `iobj` (`422`).
pub const IOBJ: SymbolId = 422;
/// Dependency label `mark` (`423`).
pub const MARK: SymbolId = 423;
/// Dependency label `meta` (`424`).
pub const META: SymbolId = 424;
/// Dependency label `neg` (`425`).
pub const NEG: SymbolId = 425;
/// Dependency label `nmod` (`426`).
pub const NMOD: SymbolId = 426;
/// Dependency label `nn` (`427`).
pub const NN: SymbolId = 427;
/// Dependency label `npadvmod` (`428`).
pub const NPADVMOD: SymbolId = 428;
/// Dependency label `nsubj` (`429`).
pub const NSUBJ: SymbolId = 429;
/// Dependency label `nsubjpass` (`430`).
pub const NSUBJPASS: SymbolId = 430;
/// Dependency label `num` (`431`).
pub const NUM_DEP: SymbolId = 431;
/// Dependency label `number` (`432`).
pub const NUMBER: SymbolId = 432;
/// Dependency label `oprd` (`433`).
pub const OPRD: SymbolId = 433;
/// Dependency label `obj` (`434`).
pub const OBJ: SymbolId = 434;
/// Dependency label `obl` (`435`).
pub const OBL: SymbolId = 435;
/// Dependency label `parataxis` (`436`).
pub const PARATAXIS: SymbolId = 436;
/// Dependency label `partmod` (`437`).
pub const PARTMOD: SymbolId = 437;
/// Dependency label `pcomp` (`438`).
pub const PCOMP: SymbolId = 438;
/// Dependency label `pobj` (`439`).
pub const POBJ: SymbolId = 439;
/// Dependency label `poss` (`440`).
pub const POSS: SymbolId = 440;
/// Dependency label `possessive` (`441`).
pub const POSSESSIVE: SymbolId = 441;
/// Dependency label `preconj` (`442`).
pub const PRECONJ: SymbolId = 442;
/// Dependency label `prep` (`443`).
pub const PREP: SymbolId = 443;
/// Dependency label `prt` (`444`).
pub const PRT: SymbolId = 444;
/// Dependency label `punct` (`445`).
pub const PUNCT_DEP: SymbolId = 445;
/// Dependency label `quantmod` (`446`).
pub const QUANTMOD: SymbolId = 446;
/// Dependency label `relcl` (`447`).
pub const RELCL: SymbolId = 447;
/// Dependency label `rcmod` (`448`).
pub const RCMOD: SymbolId = 448;
/// Dependency label `root` (`449`).
pub const ROOT: SymbolId = 449;
/// Dependency label `xcomp` (`450`).
pub const XCOMP: SymbolId = 450;
/// Dependency label `acl` (`451`).
pub const ACL: SymbolId = 451;

/// `ENT_KB_ID` symbol (`452`).
pub const ENT_KB_ID: SymbolId = 452;
/// `MORPH` symbol (`453`).
pub const MORPH: SymbolId = 453;
/// `ENT_ID` symbol (`454`).
pub const ENT_ID: SymbolId = 454;
/// `IDX` symbol (`455`).
pub const IDX: SymbolId = 455;
/// Empty morphology placeholder symbol `"_"` (`456`, `symbols._` in Python spaCy).
pub const UNDERSCORE: SymbolId = 456;

const ALL_SYMBOLS: [(SymbolId, &str); SYMBOL_COUNT] = [
    (0, ""),
    (1, "IS_ALPHA"),
    (2, "IS_ASCII"),
    (3, "IS_DIGIT"),
    (4, "IS_LOWER"),
    (5, "IS_PUNCT"),
    (6, "IS_SPACE"),
    (7, "IS_TITLE"),
    (8, "IS_UPPER"),
    (9, "LIKE_URL"),
    (10, "LIKE_NUM"),
    (11, "LIKE_EMAIL"),
    (12, "IS_STOP"),
    (13, "IS_OOV_DEPRECATED"),
    (14, "IS_BRACKET"),
    (15, "IS_QUOTE"),
    (16, "IS_LEFT_PUNCT"),
    (17, "IS_RIGHT_PUNCT"),
    (18, "IS_CURRENCY"),
    (19, "FLAG19"),
    (20, "FLAG20"),
    (21, "FLAG21"),
    (22, "FLAG22"),
    (23, "FLAG23"),
    (24, "FLAG24"),
    (25, "FLAG25"),
    (26, "FLAG26"),
    (27, "FLAG27"),
    (28, "FLAG28"),
    (29, "FLAG29"),
    (30, "FLAG30"),
    (31, "FLAG31"),
    (32, "FLAG32"),
    (33, "FLAG33"),
    (34, "FLAG34"),
    (35, "FLAG35"),
    (36, "FLAG36"),
    (37, "FLAG37"),
    (38, "FLAG38"),
    (39, "FLAG39"),
    (40, "FLAG40"),
    (41, "FLAG41"),
    (42, "FLAG42"),
    (43, "FLAG43"),
    (44, "FLAG44"),
    (45, "FLAG45"),
    (46, "FLAG46"),
    (47, "FLAG47"),
    (48, "FLAG48"),
    (49, "FLAG49"),
    (50, "FLAG50"),
    (51, "FLAG51"),
    (52, "FLAG52"),
    (53, "FLAG53"),
    (54, "FLAG54"),
    (55, "FLAG55"),
    (56, "FLAG56"),
    (57, "FLAG57"),
    (58, "FLAG58"),
    (59, "FLAG59"),
    (60, "FLAG60"),
    (61, "FLAG61"),
    (62, "FLAG62"),
    (63, "FLAG63"),
    (64, "ID"),
    (65, "ORTH"),
    (66, "LOWER"),
    (67, "NORM"),
    (68, "SHAPE"),
    (69, "PREFIX"),
    (70, "SUFFIX"),
    (71, "LENGTH"),
    (72, "CLUSTER"),
    (73, "LEMMA"),
    (74, "POS"),
    (75, "TAG"),
    (76, "DEP"),
    (77, "ENT_IOB"),
    (78, "ENT_TYPE"),
    (79, "HEAD"),
    (80, "SENT_START"),
    (81, "SPACY"),
    (82, "PROB"),
    (83, "LANG"),
    (84, "ADJ"),
    (85, "ADP"),
    (86, "ADV"),
    (87, "AUX"),
    (88, "CONJ"),
    (89, "CCONJ"),
    (90, "DET"),
    (91, "INTJ"),
    (92, "NOUN"),
    (93, "NUM"),
    (94, "PART"),
    (95, "PRON"),
    (96, "PROPN"),
    (97, "PUNCT"),
    (98, "SCONJ"),
    (99, "SYM"),
    (100, "VERB"),
    (101, "X"),
    (102, "EOL"),
    (103, "SPACE"),
    (104, "DEPRECATED001"),
    (105, "DEPRECATED002"),
    (106, "DEPRECATED003"),
    (107, "DEPRECATED004"),
    (108, "DEPRECATED005"),
    (109, "DEPRECATED006"),
    (110, "DEPRECATED007"),
    (111, "DEPRECATED008"),
    (112, "DEPRECATED009"),
    (113, "DEPRECATED010"),
    (114, "DEPRECATED011"),
    (115, "DEPRECATED012"),
    (116, "DEPRECATED013"),
    (117, "DEPRECATED014"),
    (118, "DEPRECATED015"),
    (119, "DEPRECATED016"),
    (120, "DEPRECATED017"),
    (121, "DEPRECATED018"),
    (122, "DEPRECATED019"),
    (123, "DEPRECATED020"),
    (124, "DEPRECATED021"),
    (125, "DEPRECATED022"),
    (126, "DEPRECATED023"),
    (127, "DEPRECATED024"),
    (128, "DEPRECATED025"),
    (129, "DEPRECATED026"),
    (130, "DEPRECATED027"),
    (131, "DEPRECATED028"),
    (132, "DEPRECATED029"),
    (133, "DEPRECATED030"),
    (134, "DEPRECATED031"),
    (135, "DEPRECATED032"),
    (136, "DEPRECATED033"),
    (137, "DEPRECATED034"),
    (138, "DEPRECATED035"),
    (139, "DEPRECATED036"),
    (140, "DEPRECATED037"),
    (141, "DEPRECATED038"),
    (142, "DEPRECATED039"),
    (143, "DEPRECATED040"),
    (144, "DEPRECATED041"),
    (145, "DEPRECATED042"),
    (146, "DEPRECATED043"),
    (147, "DEPRECATED044"),
    (148, "DEPRECATED045"),
    (149, "DEPRECATED046"),
    (150, "DEPRECATED047"),
    (151, "DEPRECATED048"),
    (152, "DEPRECATED049"),
    (153, "DEPRECATED050"),
    (154, "DEPRECATED051"),
    (155, "DEPRECATED052"),
    (156, "DEPRECATED053"),
    (157, "DEPRECATED054"),
    (158, "DEPRECATED055"),
    (159, "DEPRECATED056"),
    (160, "DEPRECATED057"),
    (161, "DEPRECATED058"),
    (162, "DEPRECATED059"),
    (163, "DEPRECATED060"),
    (164, "DEPRECATED061"),
    (165, "DEPRECATED062"),
    (166, "DEPRECATED063"),
    (167, "DEPRECATED064"),
    (168, "DEPRECATED065"),
    (169, "DEPRECATED066"),
    (170, "DEPRECATED067"),
    (171, "DEPRECATED068"),
    (172, "DEPRECATED069"),
    (173, "DEPRECATED070"),
    (174, "DEPRECATED071"),
    (175, "DEPRECATED072"),
    (176, "DEPRECATED073"),
    (177, "DEPRECATED074"),
    (178, "DEPRECATED075"),
    (179, "DEPRECATED076"),
    (180, "DEPRECATED077"),
    (181, "DEPRECATED078"),
    (182, "DEPRECATED079"),
    (183, "DEPRECATED080"),
    (184, "DEPRECATED081"),
    (185, "DEPRECATED082"),
    (186, "DEPRECATED083"),
    (187, "DEPRECATED084"),
    (188, "DEPRECATED085"),
    (189, "DEPRECATED086"),
    (190, "DEPRECATED087"),
    (191, "DEPRECATED088"),
    (192, "DEPRECATED089"),
    (193, "DEPRECATED090"),
    (194, "DEPRECATED091"),
    (195, "DEPRECATED092"),
    (196, "DEPRECATED093"),
    (197, "DEPRECATED094"),
    (198, "DEPRECATED095"),
    (199, "DEPRECATED096"),
    (200, "DEPRECATED097"),
    (201, "DEPRECATED098"),
    (202, "DEPRECATED099"),
    (203, "DEPRECATED100"),
    (204, "DEPRECATED101"),
    (205, "DEPRECATED102"),
    (206, "DEPRECATED103"),
    (207, "DEPRECATED104"),
    (208, "DEPRECATED105"),
    (209, "DEPRECATED106"),
    (210, "DEPRECATED107"),
    (211, "DEPRECATED108"),
    (212, "DEPRECATED109"),
    (213, "DEPRECATED110"),
    (214, "DEPRECATED111"),
    (215, "DEPRECATED112"),
    (216, "DEPRECATED113"),
    (217, "DEPRECATED114"),
    (218, "DEPRECATED115"),
    (219, "DEPRECATED116"),
    (220, "DEPRECATED117"),
    (221, "DEPRECATED118"),
    (222, "DEPRECATED119"),
    (223, "DEPRECATED120"),
    (224, "DEPRECATED121"),
    (225, "DEPRECATED122"),
    (226, "DEPRECATED123"),
    (227, "DEPRECATED124"),
    (228, "DEPRECATED125"),
    (229, "DEPRECATED126"),
    (230, "DEPRECATED127"),
    (231, "DEPRECATED128"),
    (232, "DEPRECATED129"),
    (233, "DEPRECATED130"),
    (234, "DEPRECATED131"),
    (235, "DEPRECATED132"),
    (236, "DEPRECATED133"),
    (237, "DEPRECATED134"),
    (238, "DEPRECATED135"),
    (239, "DEPRECATED136"),
    (240, "DEPRECATED137"),
    (241, "DEPRECATED138"),
    (242, "DEPRECATED139"),
    (243, "DEPRECATED140"),
    (244, "DEPRECATED141"),
    (245, "DEPRECATED142"),
    (246, "DEPRECATED143"),
    (247, "DEPRECATED144"),
    (248, "DEPRECATED145"),
    (249, "DEPRECATED146"),
    (250, "DEPRECATED147"),
    (251, "DEPRECATED148"),
    (252, "DEPRECATED149"),
    (253, "DEPRECATED150"),
    (254, "DEPRECATED151"),
    (255, "DEPRECATED152"),
    (256, "DEPRECATED153"),
    (257, "DEPRECATED154"),
    (258, "DEPRECATED155"),
    (259, "DEPRECATED156"),
    (260, "DEPRECATED157"),
    (261, "DEPRECATED158"),
    (262, "DEPRECATED159"),
    (263, "DEPRECATED160"),
    (264, "DEPRECATED161"),
    (265, "DEPRECATED162"),
    (266, "DEPRECATED163"),
    (267, "DEPRECATED164"),
    (268, "DEPRECATED165"),
    (269, "DEPRECATED166"),
    (270, "DEPRECATED167"),
    (271, "DEPRECATED168"),
    (272, "DEPRECATED169"),
    (273, "DEPRECATED170"),
    (274, "DEPRECATED171"),
    (275, "DEPRECATED172"),
    (276, "DEPRECATED173"),
    (277, "DEPRECATED174"),
    (278, "DEPRECATED175"),
    (279, "DEPRECATED176"),
    (280, "DEPRECATED177"),
    (281, "DEPRECATED178"),
    (282, "DEPRECATED179"),
    (283, "DEPRECATED180"),
    (284, "DEPRECATED181"),
    (285, "DEPRECATED182"),
    (286, "DEPRECATED183"),
    (287, "DEPRECATED184"),
    (288, "DEPRECATED185"),
    (289, "DEPRECATED186"),
    (290, "DEPRECATED187"),
    (291, "DEPRECATED188"),
    (292, "DEPRECATED189"),
    (293, "DEPRECATED190"),
    (294, "DEPRECATED191"),
    (295, "DEPRECATED192"),
    (296, "DEPRECATED193"),
    (297, "DEPRECATED194"),
    (298, "DEPRECATED195"),
    (299, "DEPRECATED196"),
    (300, "DEPRECATED197"),
    (301, "DEPRECATED198"),
    (302, "DEPRECATED199"),
    (303, "DEPRECATED200"),
    (304, "DEPRECATED201"),
    (305, "DEPRECATED202"),
    (306, "DEPRECATED203"),
    (307, "DEPRECATED204"),
    (308, "DEPRECATED205"),
    (309, "DEPRECATED206"),
    (310, "DEPRECATED207"),
    (311, "DEPRECATED208"),
    (312, "DEPRECATED209"),
    (313, "DEPRECATED210"),
    (314, "DEPRECATED211"),
    (315, "DEPRECATED212"),
    (316, "DEPRECATED213"),
    (317, "DEPRECATED214"),
    (318, "DEPRECATED215"),
    (319, "DEPRECATED216"),
    (320, "DEPRECATED217"),
    (321, "DEPRECATED218"),
    (322, "DEPRECATED219"),
    (323, "DEPRECATED220"),
    (324, "DEPRECATED221"),
    (325, "DEPRECATED222"),
    (326, "DEPRECATED223"),
    (327, "DEPRECATED224"),
    (328, "DEPRECATED225"),
    (329, "DEPRECATED226"),
    (330, "DEPRECATED227"),
    (331, "DEPRECATED228"),
    (332, "DEPRECATED229"),
    (333, "DEPRECATED230"),
    (334, "DEPRECATED231"),
    (335, "DEPRECATED232"),
    (336, "DEPRECATED233"),
    (337, "DEPRECATED234"),
    (338, "DEPRECATED235"),
    (339, "DEPRECATED236"),
    (340, "DEPRECATED237"),
    (341, "DEPRECATED238"),
    (342, "DEPRECATED239"),
    (343, "DEPRECATED240"),
    (344, "DEPRECATED241"),
    (345, "DEPRECATED242"),
    (346, "DEPRECATED243"),
    (347, "DEPRECATED244"),
    (348, "DEPRECATED245"),
    (349, "DEPRECATED246"),
    (350, "DEPRECATED247"),
    (351, "DEPRECATED248"),
    (352, "DEPRECATED249"),
    (353, "DEPRECATED250"),
    (354, "DEPRECATED251"),
    (355, "DEPRECATED252"),
    (356, "DEPRECATED253"),
    (357, "DEPRECATED254"),
    (358, "DEPRECATED255"),
    (359, "DEPRECATED256"),
    (360, "DEPRECATED257"),
    (361, "DEPRECATED258"),
    (362, "DEPRECATED259"),
    (363, "DEPRECATED260"),
    (364, "DEPRECATED261"),
    (365, "DEPRECATED262"),
    (366, "DEPRECATED263"),
    (367, "DEPRECATED264"),
    (368, "DEPRECATED265"),
    (369, "DEPRECATED266"),
    (370, "DEPRECATED267"),
    (371, "DEPRECATED268"),
    (372, "DEPRECATED269"),
    (373, "DEPRECATED270"),
    (374, "DEPRECATED271"),
    (375, "DEPRECATED272"),
    (376, "DEPRECATED273"),
    (377, "DEPRECATED274"),
    (378, "DEPRECATED275"),
    (379, "DEPRECATED276"),
    (380, "PERSON"),
    (381, "NORP"),
    (382, "FACILITY"),
    (383, "ORG"),
    (384, "GPE"),
    (385, "LOC"),
    (386, "PRODUCT"),
    (387, "EVENT"),
    (388, "WORK_OF_ART"),
    (389, "LANGUAGE"),
    (390, "LAW"),
    (391, "DATE"),
    (392, "TIME"),
    (393, "PERCENT"),
    (394, "MONEY"),
    (395, "QUANTITY"),
    (396, "ORDINAL"),
    (397, "CARDINAL"),
    (398, "acomp"),
    (399, "advcl"),
    (400, "advmod"),
    (401, "agent"),
    (402, "amod"),
    (403, "appos"),
    (404, "attr"),
    (405, "aux"),
    (406, "auxpass"),
    (407, "cc"),
    (408, "ccomp"),
    (409, "complm"),
    (410, "conj"),
    (411, "cop"),
    (412, "csubj"),
    (413, "csubjpass"),
    (414, "dep"),
    (415, "det"),
    (416, "dobj"),
    (417, "expl"),
    (418, "hmod"),
    (419, "hyph"),
    (420, "infmod"),
    (421, "intj"),
    (422, "iobj"),
    (423, "mark"),
    (424, "meta"),
    (425, "neg"),
    (426, "nmod"),
    (427, "nn"),
    (428, "npadvmod"),
    (429, "nsubj"),
    (430, "nsubjpass"),
    (431, "num"),
    (432, "number"),
    (433, "oprd"),
    (434, "obj"),
    (435, "obl"),
    (436, "parataxis"),
    (437, "partmod"),
    (438, "pcomp"),
    (439, "pobj"),
    (440, "poss"),
    (441, "possessive"),
    (442, "preconj"),
    (443, "prep"),
    (444, "prt"),
    (445, "punct"),
    (446, "quantmod"),
    (447, "relcl"),
    (448, "rcmod"),
    (449, "root"),
    (450, "xcomp"),
    (451, "acl"),
    (452, "ENT_KB_ID"),
    (453, "MORPH"),
    (454, "ENT_ID"),
    (455, "IDX"),
    (456, "_"),
];

/// Return the reserved [`SymbolId`] for an exact spaCy symbol name, or `None` if not reserved.
#[must_use]
pub fn id_from_name(name: &str) -> Option<SymbolId> {
    if let Some(rest) = name.strip_prefix("FLAG") {
        let bytes = rest.as_bytes();
        if bytes.len() == 2 && bytes[0].is_ascii_digit() && bytes[1].is_ascii_digit() {
            let n = u64::from((bytes[0] - b'0') * 10 + (bytes[1] - b'0'));
            if (19..=63).contains(&n) {
                return Some(n);
            }
        }
        return None;
    }

    if let Some(rest) = name.strip_prefix("DEPRECATED") {
        let bytes = rest.as_bytes();
        if bytes.len() == 3
            && bytes[0].is_ascii_digit()
            && bytes[1].is_ascii_digit()
            && bytes[2].is_ascii_digit()
        {
            let n = u64::from(bytes[0] - b'0') * 100
                + u64::from(bytes[1] - b'0') * 10
                + u64::from(bytes[2] - b'0');
            if (1..=276).contains(&n) {
                return Some(103 + n);
            }
        }
        return None;
    }

    match name {
        "" => Some(NIL),
        "IS_ALPHA" => Some(IS_ALPHA),
        "IS_ASCII" => Some(IS_ASCII),
        "IS_DIGIT" => Some(IS_DIGIT),
        "IS_LOWER" => Some(IS_LOWER),
        "IS_PUNCT" => Some(IS_PUNCT),
        "IS_SPACE" => Some(IS_SPACE),
        "IS_TITLE" => Some(IS_TITLE),
        "IS_UPPER" => Some(IS_UPPER),
        "LIKE_URL" => Some(LIKE_URL),
        "LIKE_NUM" => Some(LIKE_NUM),
        "LIKE_EMAIL" => Some(LIKE_EMAIL),
        "IS_STOP" => Some(IS_STOP),
        "IS_OOV_DEPRECATED" => Some(IS_OOV_DEPRECATED),
        "IS_BRACKET" => Some(IS_BRACKET),
        "IS_QUOTE" => Some(IS_QUOTE),
        "IS_LEFT_PUNCT" => Some(IS_LEFT_PUNCT),
        "IS_RIGHT_PUNCT" => Some(IS_RIGHT_PUNCT),
        "IS_CURRENCY" => Some(IS_CURRENCY),
        "ID" => Some(ID),
        "ORTH" => Some(ORTH),
        "LOWER" => Some(LOWER),
        "NORM" => Some(NORM),
        "SHAPE" => Some(SHAPE),
        "PREFIX" => Some(PREFIX),
        "SUFFIX" => Some(SUFFIX),
        "LENGTH" => Some(LENGTH),
        "CLUSTER" => Some(CLUSTER),
        "LEMMA" => Some(LEMMA),
        "POS" => Some(POS),
        "TAG" => Some(TAG),
        "DEP" => Some(DEP),
        "ENT_IOB" => Some(ENT_IOB),
        "ENT_TYPE" => Some(ENT_TYPE),
        "HEAD" => Some(HEAD),
        "SENT_START" => Some(SENT_START),
        "SPACY" => Some(SPACY),
        "PROB" => Some(PROB),
        "LANG" => Some(LANG),
        "ADJ" => Some(ADJ),
        "ADP" => Some(ADP),
        "ADV" => Some(ADV),
        "AUX" => Some(AUX),
        "CONJ" => Some(CONJ),
        "CCONJ" => Some(CCONJ),
        "DET" => Some(DET),
        "INTJ" => Some(INTJ),
        "NOUN" => Some(NOUN),
        "NUM" => Some(NUM),
        "PART" => Some(PART),
        "PRON" => Some(PRON),
        "PROPN" => Some(PROPN),
        "PUNCT" => Some(PUNCT),
        "SCONJ" => Some(SCONJ),
        "SYM" => Some(SYM),
        "VERB" => Some(VERB),
        "X" => Some(X),
        "EOL" => Some(EOL),
        "SPACE" => Some(SPACE),
        "PERSON" => Some(PERSON),
        "NORP" => Some(NORP),
        "FACILITY" => Some(FACILITY),
        "ORG" => Some(ORG),
        "GPE" => Some(GPE),
        "LOC" => Some(LOC),
        "PRODUCT" => Some(PRODUCT),
        "EVENT" => Some(EVENT),
        "WORK_OF_ART" => Some(WORK_OF_ART),
        "LANGUAGE" => Some(LANGUAGE),
        "LAW" => Some(LAW),
        "DATE" => Some(DATE),
        "TIME" => Some(TIME),
        "PERCENT" => Some(PERCENT),
        "MONEY" => Some(MONEY),
        "QUANTITY" => Some(QUANTITY),
        "ORDINAL" => Some(ORDINAL),
        "CARDINAL" => Some(CARDINAL),
        "acomp" => Some(ACOMP),
        "advcl" => Some(ADVCL),
        "advmod" => Some(ADVMOD),
        "agent" => Some(AGENT),
        "amod" => Some(AMOD),
        "appos" => Some(APPOS),
        "attr" => Some(ATTR),
        "aux" => Some(AUX_DEP),
        "auxpass" => Some(AUXPASS),
        "cc" => Some(CC),
        "ccomp" => Some(CCOMP),
        "complm" => Some(COMPLM),
        "conj" => Some(CONJ_DEP),
        "cop" => Some(COP),
        "csubj" => Some(CSUBJ),
        "csubjpass" => Some(CSUBJPASS),
        "dep" => Some(DEP_LABEL),
        "det" => Some(DET_DEP),
        "dobj" => Some(DOBJ),
        "expl" => Some(EXPL),
        "hmod" => Some(HMOD),
        "hyph" => Some(HYPH),
        "infmod" => Some(INFMOD),
        "intj" => Some(INTJ_DEP),
        "iobj" => Some(IOBJ),
        "mark" => Some(MARK),
        "meta" => Some(META),
        "neg" => Some(NEG),
        "nmod" => Some(NMOD),
        "nn" => Some(NN),
        "npadvmod" => Some(NPADVMOD),
        "nsubj" => Some(NSUBJ),
        "nsubjpass" => Some(NSUBJPASS),
        "num" => Some(NUM_DEP),
        "number" => Some(NUMBER),
        "oprd" => Some(OPRD),
        "obj" => Some(OBJ),
        "obl" => Some(OBL),
        "parataxis" => Some(PARATAXIS),
        "partmod" => Some(PARTMOD),
        "pcomp" => Some(PCOMP),
        "pobj" => Some(POBJ),
        "poss" => Some(POSS),
        "possessive" => Some(POSSESSIVE),
        "preconj" => Some(PRECONJ),
        "prep" => Some(PREP),
        "prt" => Some(PRT),
        "punct" => Some(PUNCT_DEP),
        "quantmod" => Some(QUANTMOD),
        "relcl" => Some(RELCL),
        "rcmod" => Some(RCMOD),
        "root" => Some(ROOT),
        "xcomp" => Some(XCOMP),
        "acl" => Some(ACL),
        "ENT_KB_ID" => Some(ENT_KB_ID),
        "MORPH" => Some(MORPH),
        "ENT_ID" => Some(ENT_ID),
        "IDX" => Some(IDX),
        "_" => Some(UNDERSCORE),
        _ => None,
    }
}

/// Return the canonical string name for a reserved [`SymbolId`] (`0..457`), or `None`.
#[must_use]
pub fn name_from_id(id: SymbolId) -> Option<&'static str> {
    let idx = usize::try_from(id).ok()?;
    ALL_SYMBOLS.get(idx).map(|&(_, name)| name)
}

/// Return the complete ordered slice of all 457 reserved `(SymbolId, &str)` pairs.
#[must_use]
pub const fn all_symbols() -> &'static [(SymbolId, &'static str)] {
    &ALL_SYMBOLS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_457_symbols_roundtrip_without_gaps_or_duplicates() {
        let syms = all_symbols();
        assert_eq!(syms.len(), SYMBOL_COUNT);
        assert_eq!(syms.len(), 457);

        for (expected_idx, &(id, name)) in syms.iter().enumerate() {
            assert_eq!(id, expected_idx as u64);
            assert_eq!(name_from_id(id), Some(name));
            assert_eq!(id_from_name(name), Some(id));
        }

        assert_eq!(name_from_id(457), None);
        assert_eq!(id_from_name("FLAG18"), None);
        assert_eq!(id_from_name("FLAG64"), None);
        assert_eq!(id_from_name("DEPRECATED000"), None);
        assert_eq!(id_from_name("DEPRECATED277"), None);
        assert_eq!(id_from_name("noun"), None);
        assert_eq!(id_from_name("_"), Some(456));
        assert_eq!(id_from_name("NOUN"), Some(92));
        assert_eq!(id_from_name("VERB"), Some(100));
        assert_eq!(id_from_name("PUNCT"), Some(97));
        assert_eq!(id_from_name("SPACE"), Some(103));
    }
}
